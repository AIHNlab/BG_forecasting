# Ohio baseline metadata from Table 1

Install Poppler's `pdftotext` on PATH and obtain the [Marling and Bunescu
2020 paper](https://ceur-ws.org/Vol-2675/paper11.pdf) separately. From the
source root, with absolute paths in `PAPER` and `DATA_ROOT`, verify both
Ohio inventories without printing individual records.

```sh
OHIO_METADATA_PDF="$PAPER" python -B -c 'import sys; from data.recordings import inventory; inventory(sys.argv[1], ["Ohio2018", "Ohio2020"])' "$DATA_ROOT"
```

Use the same environment prefix for preparation. The adapter requires SHA256
`4c966cd6a9fddb8ce650bb94c21842e1136fc969914d92f5ac6337a5e1df028a`
before passing the verified bytes to Poppler in memory. Both years must have
six distinct rows each, with no repeated key across releases. For each requested
release, the training and testing XML inventories must each match exactly.

The study maps the reported Gender label to the existing biological_sex
field, uses the arithmetic midpoint of the reported age band as an estimate,
and leaves BMI unknown. The label is not independent verification of sex.
Diagnosis and pump status follow the existing Ohio baseline rules.

When `OHIO_METADATA_PDF` is set, an invalid file or a mismatch with the XML
inventory raises an error. When unset, the adapter uses the repository's
existing `DataloaderOhio` lookup for backward compatibility. Set the variable
to enable the table and XML inventory checks described above.
