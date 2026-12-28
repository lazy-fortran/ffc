program mistakes
  use pair_module, only: pair_t, set_first
  implicit none
  type(pair_t) :: p
  p%third = 1
  call set_first(1.0)
end program mistakes
