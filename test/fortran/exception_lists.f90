! ieee_all and ieee_usual element by element, in parts and as a whole
program exception_lists
  use, intrinsic :: ieee_exceptions
  implicit none
  type(ieee_flag_type) :: flag, flags(5)
  logical :: raised(5), three(3)
  integer :: i
  call ieee_set_halting_mode(ieee_all, .false.)
  do i = 1, 5
    call ieee_set_flag(ieee_all(i), mod(i, 2) == 0)
  end do
  call ieee_get_flag(ieee_all, raised)
  print *, raised
  call ieee_get_flag(ieee_all(2:4), three)
  print *, three
  do i = 1, 3
    call ieee_get_flag(ieee_usual(i), raised(i))
  end do
  print *, raised(:3)
  flag = ieee_all(4)
  flags = ieee_all
  call ieee_get_flag([flag, flags(1)], raised(:2))
  print *, raised(:2)
  call ieee_get_halting_mode(ieee_all(5:1:-1), raised)
  print *, raised, ieee_support_halting(ieee_all(i))
  call ieee_set_flag(ieee_all, .false.)
end program exception_lists
