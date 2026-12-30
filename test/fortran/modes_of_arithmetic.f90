! Flags and modes of real arithmetic: what a procedure finds, changes and leaves behind (17.3, 17.4)
module modes_of_arithmetic_m
  use, intrinsic :: ieee_arithmetic
  use, intrinsic :: ieee_exceptions
  implicit none
contains
  function third(way) result(x)
    use, intrinsic :: ieee_arithmetic                ! gfortran restores the modes only in procedures with a USE of their own
    type(ieee_round_type), intent(in) :: way
    real(8) :: x
    call ieee_set_rounding_mode(way)
    x = divided(1.0d0, 3.0d0)
  end function third

  function divided(a, b) result(x)
    real(8), intent(in) :: a, b
    real(8) :: x
    x = a/b
  end function divided

  function quotient(a, b, way) result(x)
    real, intent(in) :: a, b
    type(ieee_round_type), intent(in) :: way
    type(ieee_round_type) :: old
    real :: x
    call ieee_get_rounding_mode(old)
    call ieee_set_rounding_mode(way)
    x = a/b
    call ieee_set_rounding_mode(old)
  end function quotient

  subroutine both_ways(a, b, low, high)              ! the same quotient twice
    use, intrinsic :: ieee_arithmetic
    real(8), intent(in) :: a, b
    real(8), intent(out) :: low, high
    call ieee_set_rounding_mode(ieee_down)
    low = a/b
    call ieee_set_rounding_mode(ieee_up)
    high = a/b
  end subroutine both_ways

  subroutine look(name)
    use, intrinsic :: ieee_exceptions
    character(*), intent(in) :: name
    logical :: is_set(5)
    call ieee_get_flag(ieee_all, is_set)
    print '(a, 5l2)', name, is_set
  end subroutine look

  subroutine begins_quiet(x, y)
    use, intrinsic :: ieee_exceptions
    real(8), intent(in) :: x, y
    real(8) :: z
    logical :: before, behind
    call ieee_get_flag(ieee_divide_by_zero, before)
    z = x/y                                          ! nobody reads it
    call ieee_get_flag(ieee_divide_by_zero, behind)
    print '(a, 2l2)', 'divide by zero', before, behind
  end subroutine begins_quiet
end module modes_of_arithmetic_m

module users_m
  use modes_of_arithmetic_m, only: quotient, both_ways
  use, intrinsic :: ieee_arithmetic, only: ieee_down, ieee_up
  implicit none
contains
  subroutine compare()                               ! calls no procedure of the intrinsic modules itself
    real :: low, high
    real(8) :: a, b
    low = quotient(1.0, 3.0, ieee_down)
    high = quotient(1.0, 3.0, ieee_up)
    print '(a, 2z9.8, l2)', 'inlined', low, high, high == nearest(low, 1.0)
    call both_ways(1.0d0, 10.0d0, a, b)
    print '(a, 2z17.16)', 'both ways', a, b
  end subroutine compare
end module users_m

program modes_of_arithmetic
  use modes_of_arithmetic_m
  use users_m
  implicit none
  type(ieee_round_type) :: way
  real(8) :: nan, x
  logical :: is_set, answers(4)
  call compare()
  x = third(ieee_up)
  call ieee_get_rounding_mode(way)
  print '(a, l2)', 'nearest again', way == ieee_nearest
  call ieee_set_flag(ieee_all, .false.)
  call ieee_set_flag(ieee_divide_by_zero, .true.)
  call look('quiet in the procedure')
  call ieee_get_flag(ieee_divide_by_zero, is_set)
  print '(a, l2)', 'signals again', is_set
  call ieee_set_flag(ieee_all, .false.)
  call begins_quiet(1.0d0, 0.0d0)
  call ieee_get_flag(ieee_divide_by_zero, is_set)
  print '(a, l2)', 'signals behind', is_set
  call ieee_set_flag(ieee_all, .false.)
  nan = ieee_value(nan, ieee_quiet_nan)
  answers = [ieee_quiet_le(0.0d0, nan), ieee_quiet_lt(nan, 1.0d0), ieee_quiet_ge(-0.0d0, 0.0d0), ieee_quiet_gt(-1.0d0, -2.0d0)]
  call ieee_get_flag(ieee_invalid, is_set)
  print '(a, 5l2)', 'quiet', answers, is_set
end program modes_of_arithmetic
