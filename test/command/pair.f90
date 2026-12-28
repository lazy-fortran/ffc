! set_second is missing for one of the two
program pair
  use pair_module, only: pair_t, set_first, set_second, show
  implicit none
  type(pair_t) :: right, wrong
  call set_first(right)
  call set_second(right)
  call set_first(wrong)
  call show(  wrong)
  call show(right)
end program pair
