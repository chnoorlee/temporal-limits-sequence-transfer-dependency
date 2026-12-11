# Random and component gene splits

Run the public replay from this directory using Python and NumPy.

~~~sh
python replay_split_results.py
~~~

The three OOF archives contain fixed held-out predictions, fold assignments, gene IDs, component IDs, observed 24Q4 means and fold-training references. The replay recomputes both designs for each predictor, their correlations and errors, alignment coverage and 5,000 paired sequence-component bootstrap draws. Compare the results with [the score table](simple_neural_identity_scores.csv). No GPU or raw gene-effect data are required for replay.

Training code uses the original processed inputs and folds, identified in [inputs.json](inputs.json), and the fitting modules supplied with the earlier benchmark. The input matrices and provider model weights are obtained separately. [Split protocol](PROTOCOL.md) and [alignment rule](alignment_protocol.md).
