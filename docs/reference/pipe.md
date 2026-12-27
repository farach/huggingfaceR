# Pipe operator

See `magrittr::%>%` for details.

## Usage

``` r
lhs %>% rhs
```

## Arguments

- lhs:

  A value or the magrittr placeholder.

- rhs:

  A function call using the magrittr semantics.

## Value

The result of calling \`rhs(lhs)\`.

## Examples

``` r
1:3 %>% sum()
#> [1] 6
```
