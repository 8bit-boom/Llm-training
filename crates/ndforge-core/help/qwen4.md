# Qwen4-35B-A3B (a mixture of experts)

## What the model is
Qwen4-35B-A3B has 256 small feed-forward blocks, the **experts**, in each of its 40 layers, and a **router** that picks 8 of them for every token. About 3.3 billion of its 56.8 billion parameters work on one token. Of the rest, 20.5 billion are one big table of word-group vectors (on layer 2; the program keeps it apart and never cuts it), 0.86 billion are a helper layer that predicts the next token, and 0.45 billion are the image part. In 16-bit it is 113.6 GB on disk. The program accepts only the 16-bit repository `Qwen/Qwen4-35B-A3B`; the FP8 copy is not supported yet.

## What works in this version
- Looking at the model (the Slim page shows its facts) and the software check: transformers 5.26 or newer and llama.cpp b12969 or newer. The page has an **Upgrade transformers** button for the first one; it changes only the program's own Python environment, only after you confirm, and puts the old version back by itself if anything fails.
- Your own text is read with the model's own chat format (a standard tokenizer copy in `tokenizer-compat`; the program never runs code that comes with a model).

## Not available yet
- **Removing experts** arrives with the measuring step (counts will be 192, 128, 96 or 64, at most half in one go). Until then nothing can be cut here.
- Cutting whole layers, making the layers thinner, trimming the big table, and growing the model.
- Trimming the vocabulary is refused for good: the big table is computed from the vocabulary size.
- vLLM and Ollama for this model are experimental and hidden until they have been tried on this PC.

## Not verified
Nothing in this version was run on the real 113 GB checkpoint or on a graphics card. The numbers come from the files' headers and from stand-in models that have the real tensor names and shapes. `docs/QWEN4_MOE.md` has the details.
