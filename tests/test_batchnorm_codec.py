"""BatchNorm v1 round trips, including scale without shift."""

import inspect
import json
import math
import struct

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dl_complexity import DataSource, ModelContext
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.compression import BinaryModelCodec, EncodedModel
from dl_complexity.integrations.torch import CategoricalLikelihood


def batch_norm(cls, affine=True, bias=False, track=True):
    kwargs = dict(affine=affine, track_running_stats=track)
    if "bias" in inspect.signature(cls).parameters:
        return cls(3, bias=bias, **kwargs)
    layer = cls(3, **kwargs)
    if not bias:
        layer.register_parameter("bias", None)
    return layer


@pytest.mark.parametrize("cls", [nn.BatchNorm1d, nn.BatchNorm2d])
@pytest.mark.parametrize("encoding", ["dense", "sparse", "low_rank", "quantized"])
@pytest.mark.parametrize("affine,bias", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("track", [False, True])
def test_nested_batchnorm_round_trip(cls, encoding, affine, bias, track):
    layer = batch_norm(cls, affine, bias, track).eval()
    model = nn.Sequential(nn.Sequential(layer))
    if affine:
        layer.weight.requires_grad_(False)
    if track:
        layer.running_mean.fill_(0.25)
        layer.num_batches_tracked.fill_(7)
    codec = BinaryModelCodec(encoding)
    message = codec.encode(model)
    if bias or not affine:
        # Legacy v1 omits the option entirely in standard configurations.
        assert b'"bias":' not in message.payload
    restored = codec.decode(message, model_factory=lambda: model)
    actual = restored[0][0]
    assert type(actual) is cls
    assert actual.affine == affine and actual.track_running_stats == track
    assert (actual.bias is not None) == bias
    assert restored.training and not actual.training
    if affine:
        assert not actual.weight.requires_grad
    # All floating state tensors here are constant, including for quantization.
    torch.testing.assert_close(
        restored.state_dict(), model.state_dict(), atol=0, rtol=0
    )
    x = torch.arange(24, dtype=torch.float32).reshape(4, 3, -1)
    if cls is nn.BatchNorm2d:
        x = x.unsqueeze(-1)
    torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)


def test_missing_bias_must_be_explicit_in_batchnorm_schema():
    codec = BinaryModelCodec()
    encoded = codec.encode(batch_norm(nn.BatchNorm1d))
    with pytest.raises(ValueError, match="model_factory disagrees"):
        codec.decode(encoded, model_factory=lambda: nn.BatchNorm1d(3))
    # An ambiguous legacy message must not silently acquire a bias parameter.
    prefix = b"DLCM\x01"
    start = len(prefix) + 8
    end = start + struct.unpack(">Q", encoded.payload[len(prefix) : start])[0]
    metadata = json.loads(encoded.payload[start:end])
    del metadata["architecture"]["options"]["bias"]
    header = json.dumps(metadata).encode()
    ambiguous = EncodedModel(
        prefix + struct.pack(">Q", len(header)) + header + encoded.payload[end:]
    )
    with pytest.raises(ValueError, match="Missing key"):
        codec.decode(ambiguous)


def test_two_part_uses_decoded_bias_free_batchnorm_and_physical_bits():
    model = batch_norm(nn.BatchNorm1d).eval().double()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([0.0, 0.3, 1.0]))
    x = torch.eye(3, dtype=torch.double)
    y = torch.arange(3)
    codec = BinaryModelCodec("quantized", bits=1)
    message = codec.encode(model)
    decoded = codec.decode(message)
    assert decoded.bias is None
    nll = F.cross_entropy(decoded(x), y, reduction="sum").item()
    assert nll != pytest.approx(F.cross_entropy(model(x), y, reduction="sum").item())
    terms = prepare_two_part(
        ModelContext(model, likelihood=CategoricalLikelihood()),
        data=DataSource.from_tensors(x, y),
        codec=codec,
    )
    bits = 8 * len(message.payload)
    assert terms.model_bits == bits
    assert terms.data_nll.item() == pytest.approx(nll)
    for unit, divisor in [("bits", math.log(2)), ("nats", 1.0)]:
        result = TwoPartMDL(unit=unit).estimate(inputs=terms)
        assert result.primary.value.item() == pytest.approx(
            (bits * math.log(2) + nll) / divisor
        )
