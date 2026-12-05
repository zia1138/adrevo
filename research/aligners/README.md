# aligners

Exploring evolution of new syncmer schmes using the code base from
[strobealign](https://github.com/ksahlin/strobealign).

The key question is to see if the evolved syncmer schemes generalize
to the evaluations present in [strobealign-evaluation](https://github.com/NBISweden/strobealign-evaluation).

The code in syncmer-eval evolves a drop-in replacement for 
strobealign/src/seeding/syncmers.rs that achieves a better balance
of density and coverage (hopefully).
