# Inspect Hugging Face Credits

Read the authenticated user's credits or an organization's credits. This
function only requests the balance. It never initiates a purchase.

## Usage

``` r
hf_get_credits(organization = NULL, token = NULL)
```

## Arguments

- organization:

  Optional organization name. The default is the authenticated
  individual, independent of HF_BILL_TO.

- token:

  Hugging Face token with access to the requested account.

## Value

A list with the native Hub balance, billing mode and breakdown.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_get_credits()
hf_get_credits(organization = "my-org")
} # }
```
