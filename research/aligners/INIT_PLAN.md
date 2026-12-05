
I've provided the code for strobealign in this folder which uses the ideas in this paper:
(Multi-context seeds enable fast and high-accuracy read mapping)[https://pmc.ncbi.nlm.nih.gov/articles/PMC13059148/]

I want to improve the on the syncmer algorithm in strobealign/src/seeding/syncmers.rs such that
the accuracy and the speed of strobealign is improved. 

Ideally for a reference and a mutated sequences, the k-mers selected by the 
algorithm should have high coverage accross homologious regions and as few k-mers should be selected as possible to 
in the face of repetative sequence, mutations, and indels.

Keeping the code in strobealign/src/seeding/syncmers.rs unchanged.

Create a simulator that generates a 10kb DNA-sequence with some amount of reptitive sequence.
Simulate evolution by starting start with a perfect alignment of identical copies of
the generated sequence and introduce insertions and deletions substutions while maintaining
DNA alignment. 

Have an option to print these alignments so that I can inspect them.

Separately select k-mers from the reference and mutated sequences storing the position of the k-mer selected.
Use the alignment to determine if the k-mers selected from the reference and mutated sequence are in the same position.

On the alignment the k-mer's position must be the same on the reference and
the mutated sequence to contribute to coverage.

The coverage of k-mers in the same position should be the length of the alignment
divided by the bases the selected k-mers cover. 

As few k-mers must be selected as possible. The length of the sequences can provided
you with the possible k-mers.

I'd like pixi to be used to manage the rust components, but the evaluator interface should follow adrevo.


