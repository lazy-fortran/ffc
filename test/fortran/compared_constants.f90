! Comparisons of two real constants, in a procedure that is read in place of its call, against the same ones at run time
program compared_constants
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), parameter :: tiny_number = tiny(1d0)/4
  real(dp), volatile :: a, b
  real, volatile :: c, d
  a = -2; b = -1
  if (answers(-2d0, -1d0) /= answers(a, b)) error stop 'both negative'
  a = 0; b = -a
  if (answers(0d0, -0d0) /= answers(a, b)) error stop 'zeros'
  a = 24; b = 8
  if (answers(24d0, 8d0) /= answers(a, b)) error stop 'greater'
  a = -3; b = 3
  if (answers(-3d0, 3d0) /= answers(a, b)) error stop 'signs'
  a = 0; b = tiny_number
  if (answers(0d0, tiny_number) /= answers(a, b)) error stop 'tiny'
  c = -1.5; d = -1.25
  if (short_answers(-1.5, -1.25) /= short_answers(c, d)) error stop 'short, negative'
  c = 1.5; d = 1.5
  if (short_answers(1.5, 1.5) /= short_answers(c, d)) error stop 'short, equal'
  if (answers(-2d0, -1d0) /= 14 .or. answers(24d0, 8d0) /= 50 .or. answers(0d0, -0d0) /= 41) error stop 'order'
  print '(a)', 'fine'
contains
  integer function answers(x, y)                     ! one bit each for == /= < <= > >=
    real(dp), intent(in) :: x, y
    answers = 0
    if (x == y) answers = answers + 1
    if (x /= y) answers = answers + 2
    if (x < y) answers = answers + 4
    if (x <= y) answers = answers + 8
    if (x > y) answers = answers + 16
    if (x >= y) answers = answers + 32
  end function answers

  integer function short_answers(x, y)
    real, intent(in) :: x, y
    short_answers = 0
    if (x == y) short_answers = short_answers + 1
    if (x /= y) short_answers = short_answers + 2
    if (x < y) short_answers = short_answers + 4
    if (x <= y) short_answers = short_answers + 8
    if (x > y) short_answers = short_answers + 16
    if (x >= y) short_answers = short_answers + 32
  end function short_answers
end program compared_constants
