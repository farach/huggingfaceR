# List Licenses

Find license IDs by name or label. Keep the `license:` prefix when using
the result as a model tag.

## Usage

``` r
hf_list_licenses(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A character vector of matching license identifiers.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_licenses("^MIT$")
} # }
```
