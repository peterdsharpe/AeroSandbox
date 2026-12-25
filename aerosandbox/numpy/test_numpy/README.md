# Tests of `aerosandbox.numpy`

`test_matches_numpy.py` has a table of functions, inputs, and shapes. For each line, it checks that `aerosandbox.numpy` gives the same result as NumPy (or, for functions that NumPy does not have, as a definition that is written out there), for NumPy arrays and for CasADi types in any position, and that the derivatives are right. To test a new function, add a line there first.

The other files, one per module, have what does not fit into this table: errors, special values, exact results for polynomials, and faults that were fixed.
