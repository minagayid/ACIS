# Identity control on measured features

**Above chance.** Top-1 0.285 against a chance rate of 0.040.

Corpus: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed. 4254 units from 25 dogs in 3458 recordings. Representation: dsp (23 values per unit). Probe: softmax regression, 25 classes.

## Why this run exists

The control used to read the YAMNet embedding unconditionally. Where no TFLite runtime is installed that matrix is empty, so the probe fitted nothing and returned chance by construction; the number was published anyway. A chance result from an empty matrix is not evidence about measured features, and it is not evidence about identity either. This run uses the features every machine computes.

## The numbers

| Split | Held out | Train units | Test units | Top-1 | Top-5 | Chance top-1 | Chance top-5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Session-disjoint (honest) | 864 whole recordings | 3203 | 1051 | 0.285 | 0.719 | 0.040 | 0.200 |
| Clip-level (leaky, for contrast) | random 25% of units | 3190 | 1064 | 0.302 | 0.702 | 0.040 | 0.200 |

## How to read it

Closed-set identity cannot be made dog-disjoint - holding out a whole dog leaves no class to predict - so the discipline here is holding out whole recordings. A clip-level split would let a model recognise a bark by its neighbour from the same session; the leaky row is in the table only to show how much that inflates the number, and nothing in this repository should be read from it.

The claim this supports: measured acoustic summaries do not carry individual identity on this corpus, so any per-animal result reported from them is not riding on identity. The claim it does not support: that identity is absent from dog barks. Earlier runs found identity in the YAMNet embedding and not in these summaries, which is consistent with this control and is the reason the embedding path stays in the evaluation.
