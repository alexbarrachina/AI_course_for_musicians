# AI course for musicians

Course material: browser apps about deep learning (`Examples/*.html`), exercise notebooks (`Examples/Exercises/`) and music transformer notebooks (`Transformers_music/`).

This repository is public. Do not commit personal data or keys.

## Web apps

- Each app is one offline HTML file in `Examples/`. Do not add external libraries or split a file.
- `*_game.html` files are the gamified versions, in Catalan. The other apps are the originals, in English. Do not change an original when you work on its game.
- Before you plan, build or change a game, read `Examples/GAMIFICATION.md` and follow it. When the user gives new general feedback about the games, add it there.
- Wrap a page's script in a function, `(()=>{ … })();`. Never wrap it in a plain block, `{ … }`. With a plain block, the page loads in Safari but the app does not start ("Can't find variable").
- Some files hold a network or images in one very long line (`<script id="blob">` or `<script id="model">`). Never print that line: search with `grep -n … | cut -c1-200`, and read the file in parts.

## What the user decided for each game

Do not undo these decisions unless the user asks.

| File | Page title | Decisions |
|---|---|---|
| `perceptron_game.html` | Qui canta? | Choir story. Four levels. The sigmoid and step switch stays in the free lab. `perceptron_game_en.html` is an older English copy. |
| `three_class_game.html` | Qui toca? | Three levels: softmax, hidden layer, rings. Two extras, not gamified. |
| `overfitting_game.html` | Admès? | Esmuc entrance audition story. No K-fold and no test set. In round 3.2 the student decides from the loss only, so accuracy stays hidden until the round is solved. |
| `mnist_game.html` | Quina xifra? | Image recognizer: no musical story, no sound. The network is fully connected, so do not call it a CNN. |
| `loss_landscape_game.html` | Cap al fons | No story, no sound. Two levels of three rounds. The ReLU neuron stays in the free lab. |

## Check a change

- Open the changed page in a real browser and play the changed rounds. Check the console for errors. Check 1440 px, tablet (820 px) and phone (375 px) widths.
- To serve the apps: `python3 -m http.server 8811 --directory Examples`.
- In a cloud session, use a headless browser if one is available. The instructions about the Mac in `GAMIFICATION.md` do not apply there.
- If you could not open the page, tell the user. Do not say that it works.

## Deliver a change

- In a cloud session, use one branch per task, and tell the user to merge it into `main`. The next session starts from `main`.
- Commit only the files of the task. Do not add model checkpoints (`*.pt`).
- Each game also has a private claude.ai page (artifact) with the title in the table. If you have the tools for it, update that page. Do not create a second one. If you do not have them, tell the user.
