# Cohort and measurement checks

Of the 1,178 ModelIDs with 24Q4 gene-effect rows and metadata, 1,103 also had an expression row. All 75 previously screened models in the 26Q3 panel lacked an expression row. The 183 ModelIDs in the stricter panel were absent from the 24Q4 gene-effect matrix. [Source digests and counts](cohort_and_inputs.json)

The exact sequence match retained 17,765 UniProt ProtT5 vectors. Of these, 2,150 sequences exceed 1,022 residues. The longest retained sequence has 8,797 residues. Release-specific window handling for the precomputed ProtT5 vectors was undocumented. ESM-2 used overlapping 1,022-residue windows.

The [distance protocol](distance_plan.md) and [gene-level distances and error summaries](distance/) describe quartiles using only outer-training neighbours. From this directory, with the matched UniProt matrix reconstructed from its release, run the following command.

~~~sh
python prott5_distance.py ../../BiB_revision_20261206/Evidence/prott5/matched ../../BiB_revision_20261206/Evidence/prott5/run_01 ../../BiB_revision_20261209/Neural/run distance
~~~
