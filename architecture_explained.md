# Molecular OCR Architecture — Explained in Plain Language

## The Big Picture

The model looks at a picture of a molecule (like a chemistry diagram you'd see in a textbook) and writes out a text code called SMILES that describes that molecule's structure. Think of it like someone looking at a blueprint and writing down the building instructions.

## Each Step, Left to Right

### 1. Input Image (300x300 pixels)
This is just the picture of the molecule — black lines for bonds, letters for atoms (C, N, O, etc.), wedges for 3D shape. It gets resized to a 300x300 pixel square.

### 2. Augmentation
During training only, the image gets slightly wiggled — tiny rotations, shifts, brightness changes — so the model doesn't memorize exact pixel positions. It's like studying flashcards that are slightly smudged each time so you learn the concept, not the specific card. Importantly, we **don't** flip images horizontally because that would reverse the molecule's 3D handedness (like turning a left glove into a right glove).

### 3. ResNet18 CNN (the "eyes")
This is a pretrained image recognition network — it was originally trained to recognize dogs, cats, cars, etc. on millions of photos. We repurpose it to look at molecule drawings instead. It works in stages:
- **Conv1 + MaxPool**: Detects basic edges, lines, and corners
- **Layer 1-2**: Recognizes simple patterns like bond lines, letter shapes, ring outlines
- **Layer 3-4**: Combines those into higher-level features like "this looks like a benzene ring" or "this is a carboxyl group"

The output is a 10x10 grid of feature descriptions — like dividing the image into 100 patches and writing a summary of what's in each patch. Each summary is a list of 512 numbers.

### 4. Flatten + Linear Projection
The 10x10 grid of 512-number summaries gets reshaped into a flat list of 100 "tokens" (one per patch), and each token is compressed from 512 numbers down to 128 numbers. This makes everything smaller and faster to work with.

### 5. Positional Embedding
The model needs to know **where** each patch came from in the image (top-left? bottom-right?). We add a learned "address tag" to each token — like numbering the patches so the model knows their spatial arrangement. Without this, the model would see 100 patches but wouldn't know which was next to which.

### 6. Encoder Self-Attention (2 layers)
This is where patches "talk to each other." Each patch looks at all 99 other patches and asks "which of you are relevant to understanding me?" For example, a patch containing part of a ring can look at other patches containing the rest of that ring and realize they're connected. This happens twice (2 layers), refining the understanding each time.

Each layer has:
- **LayerNorm**: Stabilizes the numbers so they don't get too big or small
- **Self-Attention (4 heads)**: Four parallel "conversations" between patches, each focusing on different relationships
- **FFN (Feed-Forward Network)**: A small neural network that processes each patch's updated information individually

The output — called "memory" — is still 100 tokens x 128 numbers, but now each token is aware of the whole image, not just its local patch.

### 7. Transformer Decoder (7 layers) — the "writer"
This is the part that actually writes the SMILES text, one character at a time. It's like a person writing a sentence — each new character depends on what they've already written AND what they see in the image.

Each of the 7 layers does three things:
- **Masked Self-Attention**: Looks at the characters written so far. "Masked" means it can only look backward — it can't peek at future characters (just like you write left to right)
- **Cross-Attention**: Looks at the encoder's image memory. "Which parts of the image should I focus on to decide the next character?" For instance, when writing a ring closure digit, it might attend to the patch where the ring starts
- **FFN**: Processes the combined information

During training, the correct SMILES string is fed in (called "teacher forcing" — like a student copying from an answer key while learning). During testing, it generates characters one at a time using its own previous outputs.

### 8. Linear Head
Takes the decoder's final output for each position and converts it into a probability score for each possible character (~70 options: letters like C, N, O, S; digits 1-9; special characters like (, ), =, #, @, [, ], +, -).

### 9. Beam Search + RDKit Validity Reranking
Instead of just picking the single most likely character at each step (which can lead to mistakes), the model keeps track of the **5 best partial sequences** simultaneously and explores all of them. At the end:
1. It checks each completed sequence against RDKit (a chemistry software library) to see if it's a valid molecule
2. It picks the highest-scoring sequence that's actually chemically valid
3. If none are valid, it falls back to the highest-scoring one anyway

This is like writing 5 draft sentences in parallel and then picking the best one that makes grammatical sense.

### 10. Output SMILES
The final text string — something like `CC(=O)OC1=CC=CC=C1C(=O)O` which encodes aspirin's molecular structure.

---

## Behind the Scenes

### Top-3 Checkpoint Averaging
During the 900 seconds of training, the model is evaluated every 2 minutes. The three best-performing snapshots are averaged together at the end. This smooths out the "lucky" and "unlucky" moments during training — like taking three good photos of someone and blending them together to reduce any awkward expressions.

### Training Recipe
- **150,000 molecule images** for training (expanded from the original 75,000)
- **900 seconds** of training time on an NVIDIA RTX 4070 Ti SUPER GPU
- **OneCycleLR**: The learning speed starts slow, ramps up, then gradually slows down — like easing into a run, hitting full speed, then cooling down
- **13.55 million parameters**: The total count of adjustable numbers in the model

---

*This document describes the architecture of the best model (Exp 072, val_tanimoto = 0.9011). See `architecture_diagram.png` for the visual diagram and `performance_summary.md` for the full experiment history.*
