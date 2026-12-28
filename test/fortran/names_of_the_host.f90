! Names that are not declared: in the bounds of an internal procedure and in a statement function they belong to the host
program p
  dimension y(3)
  ist(i) = i + j
  n = 3
  j = 40
  y = func(1.5)
  print *, y, ist(2)
contains
  function func(x) result(y)
    dimension y(n)
    y = x
  end function
end
