# Focused confirmatory checks following the primary experiment

The primary permutation p-value was .002 at job 8 for the seven-date smooth field. The largest independent analytic discrepancy was 3.60 standard errors at job 7 on the weighted radial transform. Neither crossed its prespecified flag. Both were chosen for investigation **after** the primary run, and the primary results stand.

Use fresh seeds, unchanged samplers and independent paths. For job 8 repeat the same full-path test using 512 paths per arm and 999 randomizations. For job 7 use 1,024 paths each from the reconstruction and a direct, recursive 2,048-step Euler chain. Check the same conditional Laplace and radial mean identities and entire-path statistic. Count the direct simulation as an extra validation, outside primary timings. Do not pool or retest these follow-ups.

Test date sensitivity of the general algorithm separately. For each new coupled field, use the same proposal stream at all three hidden calendars and at every tick on both target laws. Verify path identity under selection and invariance of every counter. This paired check is a deterministic consequence of using 2,048 internal stages. It gives no speed claim for denser dates or a comparison with all-output competitors.
