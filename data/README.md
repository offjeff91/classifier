# Data

`train.csv` (400 rows) and `test.csv` (100 rows) are **synthetic**: short English texts generated from templates, labelled `expense` or `note`, half and half. No row appears in both files.

They are deliberately not trivial: some expenses contain no digits ("paid the rent") and some notes do ("locker 809 at the gym").

Because the texts come from templates, they are easier than real notes would be. Treat accuracy measured here as an upper bound.

`test.csv` is frozen: use it only to measure, never to tune.
