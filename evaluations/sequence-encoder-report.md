# Pretrained encoder on bark-unit sequences

Corpus: canine bark units, CC-BY-NC-SA-4.0, 6097 units from 125 dogs, labels adolescent, adult, juvenile, puppy, senior.
Encoders: minilm-onnx (6 layers, 384-d, order-aware) and potion-base-8M (static, order-blind).
Folds: 5, whole dogs held out.

| Feature set | macro-F1 | balanced acc. | acc. | dog-level acc. |
| --- | ---: | ---: | ---: | ---: |
| unigram_bag | 0.233 | 0.230 | 0.299 | 0.312 |
| encoder_ordered | 0.237 | 0.231 | 0.296 | 0.328 |
| encoder_shuffled | 0.237 | 0.231 | 0.296 | 0.328 |
| transformer_ordered | 0.232 | 0.230 | 0.281 | 0.360 |
| transformer_shuffled | 0.224 | 0.222 | 0.273 | 0.352 |
| majority baseline | 0.094 | - | - | 0.296 |

`unigram_bag` is order-blind by definition. A static encoder pools token vectors, so `encoder_ordered` and `encoder_shuffled` matching exactly is the expected outcome, not a bug: it confirms the control is wired correctly. `transformer_*` runs attention, so its ordered and shuffled rows are allowed to differ - the gap between them is the part of the score that comes from sequence rather than from which symbols appear.
