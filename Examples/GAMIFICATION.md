# How to gamify a course web app (in Catalan)

Use this guide to turn a course lab (`*_lab.html`, `*_classifier.html`…) into a game, the way `perceptron_game.html`, `three_class_game.html` and `overfitting_game.html` were made. Copy their structure. Leave the original app unchanged.

## 1. Agree on the plan before writing code
1. Read the original app and list its situations.
2. Propose, without code:
   - **A musical story, only if the game needs one.** Ask the user. Use a story only when the data can mean something musical: each input, and the label, must mean something a musician knows, and the story must fit the data. For example, if the labels have noise, the person who labels must be someone who sometimes makes mistakes. Games about the training itself, such as `mnist_game.html` and `loss_landscape_game.html`, have no story and no sound.
   - **One task per situation**, solved with the app's own controls.
3. The user chooses which situations become levels. The others become **extras**: not gamified, loaded into the free lab with a question and an explanation.
4. Wait for the user to approve the story and the tasks.

## 2. Game rules (from the user's feedback)
- **Few, essential rounds:** about 4 levels of 2–3 rounds each, plus a free lab with every control.
- **A little thinking in every level.** At least one round asks the student to work something out before acting or before seeing the result: compute one gradient descent step, predict what the loss will do, say which link of a chain is 0. A short calculation or a reason, not a long exercise.
- **Solved with controls.** Each round is solved by moving sliders, drawing, training or trying sizes. Use multiple choice only for predictions and "why" questions:
  - The right answer states the concept in plain words, for example "tenir més dades d'entrenament evita l'overfitting".
  - Each wrong answer can be disproved with something on screen.
  - The question must not be answerable by just reading the chart.
- **Don't give the answer away.** Hide any number, column or ✓ that answers the task on its own. The student decides from the evidence the lesson is about, for example only the loss and the loss chart.
- **Name every input and output** in plain words: in the intro, on the axes, in the legend and on the controls. The intro says what the network is trying to learn (for example "el criteri del tribunal").
- **Never mention the notebooks.** Students don't see them, so never write "the network from notebook N". Explain the network itself in the intro, in plain words: what goes in, what each layer does, what comes out.
- **Name the network correctly.** If the user's request calls it something it is not (for example a CNN when it is fully connected), say so before building.
- **Make the effect obvious.**
  - Show it strongly: a boundary that clearly memorizes, a set where the best possible score is about 99%.
  - Avoid clutter: use a toggle to show training or validation points, not both at once.
- **One lesson per level.**
  - The win text explains why, using the real numbers of that run. Compute these numbers, don't type them in.
  - The level's "Què has après" text unlocks once the level is solved.
- **Extras go in the free lab only**, never in a level. Examples: an activation switch, K-fold.
- **Stars:** 3, minus 1 for each wrong answer and 1 for going over the round's move target. A hint appears after a wrong try.
- **Sound:**
  - Clicking a point plays it, and the sound follows the input values, not the label.
  - When two voices play together, give each its own timbre and stereo side, and never put them an octave apart.

## 3. Build
- **One offline HTML file** in `Examples/`. Reuse the existing round machinery:
  - `LV` holds the levels, each with `rounds`.
  - Each round has `mode`, `story`, `task` and `init`, plus either `goals` or `act` (optionally with `ask`/`choices`/`pick`), then `hint` and `win`.
  - `solve`, `mission`, `nav` and `learnt` handle the rest.
- **Fixed seeds** for the data and the weights, so every student sees the same game.
- **A new `localStorage` key** for each game.

## 4. Measure, then test (in the browser)
- **Use the browser preview.** Node doesn't work on the Mac, so test in the browser pane: preview `examples` (port 8811 in `.claude/launch.json`).
- **Use a test copy.** Make a temporary copy that exposes `window.__t = {S, Q, LV, load, …}`, and drive it from `javascript_tool`.
  - Delete the copy afterwards.
  - Check that the shipped file has no hooks: `grep __t` finds nothing.
- **Measure before writing texts.**
  - Run every round's numbers: accuracies, best epochs, thresholds.
  - Choose seeds and sizes that give clean, increasing trends.
  - Leave at least 2 points of margin on every threshold.
  - If the data model changes, measure every level again.
- **Play every round:**
  - Right and wrong answers, the hint and the win text, and that 3 stars are reachable.
  - Desktop and phone (375 px wide, no sideways scrolling), light and dark themes.
  - No console errors.

## 5. Catalan
- **Translate everything except deep learning terms.** Keep these in English: loss, accuracy, weight(s), bias, epoch(s), learning rate, gradient descent, (binary) cross-entropy, activation, step, sigmoid, ReLU, softmax, hidden layer, hidden units, perceptron, XOR, confusion matrix, overfitting, underfitting, early stopping, memorization, generalization, data augmentation, training/validation loss/accuracy. Also keep pitch and loudness.
- **Musical words in Catalan:** afinació, ritme, Do4 (Do4 = middle C).
- **Typography and style:**
  - Use the typographic apostrophe `’` and the quotes «…».
  - Decimals use a point, as in PyTorch (`89.7%`, `0.315`).
  - Address the student as "tu". Use the masculine plural as the generic form ("aspirants").
- **Keep the English original.** If an English copy of the game exists, ask the user before changing it.

## 6. Deliver
- **Artifact:** create or update the private artifact. Say "created" or "updated", never "published".
- **No commits** unless the user asks.
- **Report to the user:**
  - What changed, with the measured numbers.
  - What was not checked (for example, sounds measured but never heard).
  - Which choices are still yours and need the user's confirmation.
- **Then wait** for the user to play it, and apply their feedback.
