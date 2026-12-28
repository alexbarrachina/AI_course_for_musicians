# AI course for musicians

Course material: browser apps about deep learning (`Examples/*.html`), exercise notebooks (`Examples/Exercises/`) and music transformer notebooks (`Transformers_music/`).

This repository is public. Do not commit personal data or keys.

## Web apps

- Each app is one offline HTML file in `Examples/`. Do not add external libraries or split a file.
- `*_game.html` files are the gamified versions, in Catalan. `*_tour.html` files are guided tours, also in Catalan: step by step, with no game. The other apps are the originals, in English. Do not change an original when you work on its game or tour.
- Before you plan, build or change a game, read `Examples/GAMIFICATION.md` and follow it. When the user gives new general feedback about the games, add it there.
- Wrap a page's script in a function, `(()=>{ … })();`. Never wrap it in a plain block, `{ … }`. With a plain block, the page loads in Safari but the app does not start ("Can't find variable").
- Some files hold a network or images in one very long line (`<script id="blob">` or `<script id="model">`). Never print that line: search with `grep -n … | cut -c1-200`, and read the file in parts.

## What the user decided for each game

Do not undo these decisions unless the user asks.

| File | Page title | Decisions |
|---|---|---|
| `perceptron_game.html` | Qui canta? | Choir story. A short main path for beginners: four levels, 8 rounds (weights and bias, certainty, «La màquina aprèn», XOR). The other 6 rounds are three optional challenges, «Per aprofundir». Each new term has a one-line definition, and the neuron panel starts closed (approved 2026-12-25). The sigmoid and step switch stays in the free lab. `perceptron_game_en.html` is an older English copy. |
| `three_class_game.html` | Qui toca? | Three levels: softmax, hidden layer, rings. Two extras, not gamified. |
| `overfitting_game.html` | Admès? | Esmuc entrance audition story. No K-fold and no test set. Round 1.1: when the student opens the validation aspirants, the border goes back to a straight line, with at most 5 points. Level 3 has one round: the round that looked for the minimum number of aspirants was confusing and was removed. Do not say that the plane is hidden because real data have more inputs (user, 2026-12-26). |
| `mnist_game.html` | Quina xifra? | Image recognizer: no musical story, no sound. Four levels and one optional challenge, «Per aprofundir» (scrambled pixels) (user, 2026-12-27). Levels 1, 2 and 3.1 use a fully connected network: do not call it a CNN. From round 3.2 on, a small CNN trained on the same 18 000 images reads the student's drawings, because the fully connected network fails most handwritten 7s. In 3.1 the student guesses which 7s are taken for a 1, a 9 and a 2 or 3, in as few tries as possible. The CNN that never saw a 7 is above 90% sure on only 14% of the 7s, so do not say that it is often very sure. |
| `autoencoder_game.html` | Amb pocs números | Gamified from `autoencoder_viewer.html`, with its three levels (user, 2026-12-28); plan of 3 levels and 8 rounds approved the same day ("implement the plan"). No story, no sound. Level 1: self-supervised learning, input against output, and what a small code keeps. Level 2: noise removal. Level 3 uses only the decoder; the encoder comes back once, at the end of 3.3, to show the codes of 1000 real digits. In 1.1 and 2.1 the student trains a small network in the page (800 digits); the other rounds use the five networks of the original. The digits of round 1.2 are chosen so that 2 and 5 numbers turn some of them into another digit. Do not say that a network trained on noise turns a letter into a digit: it cleans letters too. Do not say that an autoencoder controls where its codes fall: that is the VAE. The network that reads the drawings is the one of `mnist_game.html`. |
| `loss_landscape_game.html` | Cap al fons | No story, no sound. Two levels, redone and approved 2026-12-25. Level 1 has no calculations: 1.1 lowers the loss of a covered problem, then sees that the line fits; 1.2 goes down in the fog, first without the slope and then with it. The derivative and the one-step η are an optional challenge, «Per aprofundir». Level 2: 2.1 is the 3D valley by hand; 2.2 and 2.3 use the wave ŷ = sin(w·x), whose loss has a local and a global minimum, and start at w = −0.5 (user, 2026-12-26). In 2.2 no constant η settles in the global minimum; in 2.3 a decreasing η does. Never ask the student to make the model oscillate: it must happen on its own. The ReLU neuron stays in the free lab. |
| `tokens_embeddings_game.html` | A trossos | Three levels: vocabulary size against sequence length, embeddings, then directions of meaning. Round 1.2 goes straight to 8 bits, with no groups of 1, 2 or 4 bits. Round 1.1 shows the map but says nothing about it, because the student has not seen a map yet. Round 2.1 presents the embedding as a new step inside the network, different from the ID (user, 2026-12-27). The student can change the sentence. Word order (situation 5 of the original) is not in this game. Level 3 reads the vectors of DistilBERT, a model that is already trained (no training of our own); its two-meaning word is «bar», not «pitch». |
| `self_attention_game.html` | On mira? | Three levels of two rounds and one optional challenge, «Per aprofundir» (query, key and value) (user, 2026-12-28). The first plan had five levels; the user removed the levels about word order and about softmax and the causal mask (2026-12-28). No story, no sound. The stories stay in English, because the network knows only English. Built from the model line and the arrow picture of `self_attention_explorer.html`. The challenge shows query, key and value as vectors, and the dot product as similarity (user, 2026-12-28): in its round 1 the student turns the query; in round 2 the student swaps only the key or only the value of «dog» for that of «cat». The positions switch stays in the free lab. In round 1.1, the picture opens on head 1 after the prediction, so its arrow to «dog» confirms the student's choice (user's playtest, 2026-12-21). |
| `cnn_game.html` | Què hi veu? | The plan of 4 levels and 8 rounds, with no story and no sound, approved 2026-12-20 ("Build it"). Built from the data line of `cnn_layer_explorer.html`. Grey squares count as truck evidence, so covering is a round only in 3.2 (the face). Redone after the user's feedback (2026-12-28): say «fragment de foto», never «peça». Level 1 is about edge detectors, not about the arithmetic of a filter; never show a filter or a map split by colour. Round 1.2 shows channels 4 and 13 as examples and the student paints channel 9. Round 2.2 combines three layer-3 figures into a face (it replaced the round on how much of the photo a value sees). A channel's number is what it adds to the score of each class, not a percentage of its maximum (only round 3.3 needs that one). In level 4 the student looks at channel 59 of layer 5 and turns off the grass channels of layer 4, until the network stops saying «gos»; then the student opens the strongest map of layer 5, which now sees green trucks. In round 1.1 the 8 fragments come from the photo on screen, and a tap on one moves the filter there (user, 2026-12-28). Not yet confirmed by the user: «your own photo» as a free-lab challenge instead of a round. |
| `latent_space_faces_tour.html` | Tot va lligat | A guided tour, not a game (user, 2026-12-21). Seven steps in four parts, then the free lab, approved 2026-12-21 ("Build it"). No stars, no story, no sound. Built from the network code and the data lines of `latent_space_faces.html`. All faces are invented; never put a photo of a real person in it. |

## Check a change

- Open the changed page in a real browser and play the changed rounds. Check the console for errors. Check 1440 px, tablet (820 px) and phone (375 px) widths.
- To serve the apps: `python3 -m http.server 8811 --directory Examples`.
- In a cloud session, use a headless browser if one is available. The instructions about the Mac in `GAMIFICATION.md` do not apply there.
- If you could not open the page, tell the user. Do not say that it works.

## Deliver a change

- In a cloud session, use one branch per task, and tell the user to merge it into `main`. The next session starts from `main`.
- Commit only the files of the task. Do not add model checkpoints (`*.pt`).
- Each game also has a private claude.ai page (artifact) with the title in the table. If you have the tools for it, update that page. Do not create a second one. If you do not have them, tell the user.
