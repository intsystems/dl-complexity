// Two equally sized groups with complementary observed frequencies.
const slider = document.querySelector(".comparison #successes");
if (slider) {
    const figure = slider.closest("figure");
    const bars = figure.querySelectorAll(".bars i");
    const choices = figure.querySelectorAll(".verdict strong");
    function updateComparison() {
        const b = Number(slider.value);
        const p = b / 50;
        const gain = 100 * (p * Math.log(2 * p) + (1 - p) * Math.log(2 * (1 - p)));
        figure.querySelector("#count-a").textContent = (50 - b) + " из 50";
        figure.querySelector("#count-b").textContent = b + " из 50";
        bars[0].style.width = (100 - 2 * b) + "%";
        bars[1].style.width = (2 * b) + "%";
        [2, Math.log(100)].forEach((penalty, index) => {
            choices[index].textContent = 2 * gain > penalty ? "Две вероятности" : "Одна вероятность";
        });
    }
    slider.hidden = false;
    slider.addEventListener("input", updateComparison);
    updateComparison();
}
