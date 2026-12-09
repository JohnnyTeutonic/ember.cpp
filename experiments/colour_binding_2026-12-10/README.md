# Colour binding and the next Ember base

10 December 2026 · CPU evaluation of native Ember replies

The broad continuation and the owner-supervised continuation were evaluated on separate held-out panels. Each colour-swap pair holds the queried person fixed and exchanges the two people’s colours. The speaker-name panel was the same for both.

| Sealed native readout | Broad trial parent | Broad continuation | Owner trial parent | Owner-supervised continuation |
| --- | ---: | ---: | ---: | ---: |
| Correct direct colour replies | 16/96 | 50/96 | 3/96 | 42/96 |
| Correct on both sides of a colour swap | 2/48 | 6/48 | 0/48 | 9/48 |
| Both people correct at both colour assignments | 0/24 | 0/24 | 0/24 | 1/24 |
| Speaker-name answers | 54/72 | 49/72 | 54/72 | 53/72 |

In the broad trial, the candidate gave the same colour on 35 of 48 direct swappable pairs. A separate frozen probe exchanged the historical names while keeping colour tokens, positions and the question fixed. The input exchange moved the signed colour contrast by 1.33 logits on average. Transferring historical colour-token activations alone moved the mean contrast by less than 0.03 logits at each of the tested sites. The probe covered blocks 7, 10, 14 and 17. It did not establish that all owner information is absent from the model.

Direct owner supervision increased the selected head's attention to both scene colours. The held-out count where both historical colour keys matched their owners fell from 12/96 to 10/96. Four previously correct speaker-name cases were lost in that continuation. Both candidates missed their registered release gates.

The next-base setup puts paired person–attribute documents into pretraining and reserves separate development and sealed colour-swap tests. Use complete scene accuracy and the existing speaker-name results to judge native chat performance. [Paperkiln curriculum and evaluator](https://github.com/JohnnyTeutonic/paperkiln/tree/master/experiments/ember_next_base_binding) · [Speaker-name baseline](../speaker_source_supervision_2026-12-09/README.md)
