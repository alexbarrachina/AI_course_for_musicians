# How to gamify a course web app (in Catalan)

Use this guide to turn a course lab (`*_lab.html`, `*_classifier.html`…) into a game, the way `perceptron_game.html`, `three_class_game.html` and `overfitting_game.html` were made. Copy their structure. Leave the original app unchanged.

## 1. Agree on the plan before writing code
1. Read the original app and list its situations.
2. Propose, without code:
   - **A musical story, only if the game needs one.** Ask the user. Use a story only when the data can mean something musical: each input, and the label, must mean something a musician knows, and the story must fit the data. For example, if the labels have noise, the person who labels must be someone who sometimes makes mistakes. Games about the training itself, such as `mnist_game.html` and `loss_landscape_game.html`, have no story and no sound.
   - **One task per situation**, solved with the app's own controls.
3. The user chooses which situations become levels. The others become **extras**: not gamified, loaded into the free lab with a question and an explanation.
4. Wait for the user to approve the story and the tasks.

### Sometimes a guided tour, not a game
For `latent_space_faces.html` the user said (2026-12-21): "maybe to create a game is not necessary. We just need a guided overview of the interesting aspects, like in the original, but guided step to step to facilitate the focus." This fits apps where the lesson comes from exploring, not from solving something. At the plan step, ask whether the app needs a game or a tour. `latent_space_faces_tour.html` («Tot va lligat») is the model to copy:
- **One step at a time.** Each step shows only the panels and controls it needs.
- **One action per step, and the page checks it.** The explanation («Què ha passat») opens only when the action is done, with the numbers of the student's own run. Then «Següent» turns on.
- **No stars, no score and no hints.** The page remembers the last step reached.
- **A little thinking, with no penalty.** A few steps start with a prediction, and the explanation compares it with what happened. A "why" question stays open until the right answer is picked.
- The rest of this guide still applies: Catalan, a free lab with every control, «Què has après», the iPad rules and the tests.

## 2. Game rules (from the user's feedback)
- **Few, essential rounds:** about 4 levels of 2–3 rounds each, plus a free lab with every control.
- **A little thinking in every level.** At least one round asks the student to work something out before acting or before seeing the result: compute one gradient descent step, predict what the loss will do, say which link of a chain is 0. A short calculation or a reason, not a long exercise.
- **Let the student live the key idea** (user, 2026-12-25, about `loss_landscape_game.html`). Finding given values mechanically teaches nothing. The student must feel why the idea is useful: for example, lowering the loss solves the problem, and the slope guides the descent. Avoid calculations in the main path; put them in an optional challenge.
- **Never ask for a failure.** Give a real goal, and let oscillation, a trapped run or a bad fit appear as a natural consequence of the student's choices (user, 2026-12-25).
- **Solved with controls.** Each round is solved by moving sliders, drawing, training or trying sizes. Use multiple choice only for predictions and "why" questions:
  - The right answer states the concept in plain words, for example "tenir més dades d'entrenament evita l'overfitting".
  - Each wrong answer can be disproved with something on screen.
  - The question must not be answerable by just reading the chart.
  - **The form of the answers must not give the right one away** (user, 2026-12-29: "it's too obvious what's the right answer: it's always the long one"). Write all the answers with about the same length and the same amount of detail. The right one is not the only one with a reason, two parts or a technical word. Put the rest of the explanation in the win text.
  - Vary the place of the right answer from question to question. `ord:[1,0,2]` next to the answers sets their order on screen; `pick`, `right` and `no` keep the index of the list. Leave amounts in their natural order.
- **Keep the controls unlocked after a round is solved.** The student can go on experimenting with the controls of that round. These extra moves change neither the stars nor the result (user, 2026-12-25).
- **Write for a beginner.** The student may have met accuracy, loss, weights and sigmoid only an hour ago (user, 2026-12-25, about `perceptron_game.html`). In that game: a short main path, the harder rounds as optional challenges, one new idea per round with a one-line definition, and a detailed panel open only in the levels where it helps.
- **Don't give the answer away.** Hide any number, column or ✓ that answers the task on its own. The student decides from the evidence the lesson is about, for example only the loss and the loss chart.
- **Name every input and output** in plain words: in the intro, on the axes, in the legend and on the controls. The intro says what the network is trying to learn (for example "el criteri del tribunal").
- **Never mention the notebooks.** Students don't see them, so never write "the network from notebook N". Explain the network itself in the intro, in plain words: what goes in, what each layer does, what comes out.
- **Show the technical name of the topic** (user, 2026-12-29), so that the student knows what they are studying. Put it above the title of the page, `<p class="tech">Overfitting</p>`, and use the same name in `index.html`.
- **Name the network correctly.** If the user's request calls it something it is not (for example a CNN when it is fully connected), say so before building.
- **Make the effect obvious.**
  - Show it strongly: a boundary that clearly memorizes, a set where the best possible score is about 99%.
  - Avoid clutter: use a toggle to show training or validation points, not both at once.
- **One lesson per level.**
  - The win text explains why, using the real numbers of that run. Compute these numbers, don't type them in.
  - The level's "Què has après" text unlocks once the level is solved.
- **Explain each idea once** (user, 2026-12-26, about `overfitting_game.html`). The last round of a level shows its win text and the level's «Què has après» text together. The win text tells what happened in this run, with its numbers; the other names the concept. Do not repeat one in the other.
- **Make the goal of a round clear at first sight** (user, 2026-12-26). If the student does not understand what the exercise is for, remove it. Name a control by what it means to the student: «Temps d’entrenament», not only «Epoch». Leave out side remarks that the task does not need.
- **Never use a word that the page has not explained** (user, 2026-12-28, about `cnn_game.html`), such as «pila» or «carta» for the parts of a drawing. Do not explain again what the page has already said.
- **Show what a part of the network finds, not its arithmetic** (user, 2026-12-28). The photo fragments that make a channel respond most teach more than its weights. Every number must mean something to the student, for example how much a channel adds to the score of «gos».
- **Draw the function and the network** (user, 2026-12-29, about `three_class_game.html`). Teach a function such as softmax with its graph, as a sigmoid is taught, not only with percentages. When a round is about a hidden layer, draw the network with it, and show what each unit does. An abstract metaphor such as «plec» does not replace the picture.
- **Prove a "why"** (user, 2026-12-28). Let the student change the cause and see the answer change, for example by turning channels off.
- **Every round must teach an idea** (user, 2026-12-28, about `autoencoder_game.html`). Before you build a round, write in one sentence what the student will know after it. Reaching a score, or watching one picture turn into another, is not enough.
- **Show the data themselves** (user, 2026-12-29, about `autoencoder_game.html`). On a map, put the real images at their coordinates, or some of them if they do not all fit. Typed symbols or a regular grid of nearly equal pictures do not show how the data are distributed.
- **Use the real term of the field** (user, 2026-12-28), with a one-line definition: «vector latent» and «latent space», not an invented word such as «codi».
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

### Make it work on iPadOS 18
The user plays the games on an iPad with iPadOS 18, and students may use Safari too. Chrome hides these problems.

- **Put the whole script in a function, never in a plain block.** With a plain block, the text appears in Safari but the game does not start ("Can't find variable"). This fault was in five games.
  ```html
  <script>
  (()=>{
  // all the code
  })();
  </script>
  ```
- **Use only features that Safari 18.0 has.** If you are not sure about one, look up "Safari on iOS" on its MDN page.
  - Not available in Safari 18.0: WebGPU, `requestIdleCallback`, `scheduler`, `navigator.vibrate`, canvas `filter` and `letterSpacing`, CSS `anchor-name`, `animation-timeline`, `field-sizing`, `interpolate-size` and `if()`.
  - Available: `roundRect`, `DecompressionStream`, `OffscreenCanvas`.
- **Do not share one off-screen canvas between several pictures.** Safari copies it late, so all the pictures can show the last drawing. In round 1.3 of `autoencoder_game.html`, the input looked the same as the output. Create a small canvas for each picture.
- **Design for a finger:**
  - Use pointer events (`pointerdown`, `pointermove`, `pointerup`), not mouse events.
  - Set `touch-action` on every canvas that the student drags: `none` if the drag goes in any direction, `pan-y` if it only goes sideways. Without it, the page scrolls instead.
  - Never put information only under the mouse pointer. A finger cannot hover, so show it on a tap too.
  - Make buttons at least 44 px high, and text fields at least 16 px, or Safari zooms in.
- **Start sound from a tap or a click.** Create the `AudioContext`, or call `resume()`, inside that event. Safari blocks sound that starts on its own.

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
  - Desktop, tablet (820 px) and phone (375 px wide, no sideways scrolling), light and dark themes.
  - No console errors.
- **Test in Safari's engine too**, not only in Chrome.
  - On the Mac, open the page in Safari. It is version 16.6, older than the iPad's, so a page that starts there should also start on the iPad.
  - In a cloud session, use Playwright's WebKit if it is available. If not, `apt-get install webkit2gtk-driver xvfb` gives WebKitGTK, which a script can drive through WebDriver. It showed the canvas fault of section 3. It is not Safari itself.
  - If you could not test in Safari, tell the user. The last test is always the user's iPad.

## 5. Catalan
- **Translate everything except deep learning terms.** Keep these in English: encoder, decoder, latent space, loss, accuracy, weight(s), bias, epoch(s), learning rate, gradient descent, (binary) cross-entropy, activation, step, sigmoid, ReLU, softmax, hidden layer, hidden units, perceptron, XOR, confusion matrix, overfitting, underfitting, early stopping, memorization, generalization, data augmentation, training/validation loss/accuracy. Also keep pitch and loudness.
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
