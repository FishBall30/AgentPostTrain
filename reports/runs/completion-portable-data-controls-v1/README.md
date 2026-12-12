# Portable frozen-data reconstruction evidence

The original author staged six files without touching production during the GPU chain. Seven CPU controls and an actual public-data reconstruction passed. The latter produced 24/16 rows and all seven physical DatasetDict files equal to the original clean-run hashes, including the restored original column order. Original Arrow inputs were not copied. Large regenerable Arrow outputs remain ignored; their exact hashes and the public gzip source are sufficient to repeat this bounded CPU operation.

Owner read-only review is separately recorded in completion-portable-data-review-v1: six source bindings, original Git B input bytes, physical output hashes, unchanged three SFT training functions, and three negative profile bindings. This is separate from the author's seven tests. No new GPU profile or SFT training is represented by these records. Production integration is intentionally deferred until all active GPU source-bound work has finished.

The first documentation manifest is preserved. The final documentation additionally checks profile completion and commits its report before formal training, so the clean-source requirement is not silently relaxed by untracked logs. Algorithm and test sources were unchanged by that documentation correction.
