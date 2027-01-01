# jaxpr

[JAXPR documentation](https://docs.jax.dev/en/latest/601/jaxpr.html)

This directory is a preliminary exploration into measuring how expensive a math algorithm is—in both computation and memory, without actually running it. Using JAX's symbolic blueprint (`jaxpr`), the scripts here inspect an algorithm's steps and data sizes on paper rather than executing them on hardware, estimating total operations ([newton_schulz_jaxpr.py](./newton_schulz_jaxpr.py), [newton_schulz_jaxpr2.py](./newton_schulz_jaxpr2.py)) and peak memory usage ([attention_jaxpr.py](./attention_jaxpr.py), [attention_jaxpr2.py](./attention_jaxpr2.py)) at virtually zero compute cost. The goal is to see whether `adrevo` can use this fast, free feedback to search for and discover more efficient algorithms.

The catch is that checking the blueprint alone cannot tell whether an algorithm actually gets the right answer, small calculation errors can add up, or unusual inputs can cause it to break. Turning this into a reliable tool would mean pairing those free blueprint checks with a few quick safeguards: flagging risky math steps up front, spot-checking answers on tiny, inexpensive examples (including tricky edge cases) in fractions of a second, and saving full-scale runs only for the most promising ideas.

Still, it is worth pursuing because it lets `adrevo` test and compare many ideas quickly without expensive hardware, steering the search toward genuinely better math rather than low-level tuning.
Tabled for now until I have more bandwidth to explore this direction in depth.
