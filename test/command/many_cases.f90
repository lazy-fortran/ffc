! select case with dense, sparse, negative, narrow and large numbers: each answer against the place in a list of the cases
module many_cases
  use, intrinsic :: iso_fortran_env, only: int8, int64
  implicit none
  integer, parameter :: dense(9) = [1, 2, 3, 4, 5, 6, 7, 8, 9], holes(8) = [-4, -2, 1, 2, 7, 9, 10, 17]
  integer, parameter :: ends(8) = [-128, -127, -126, -125, 124, 125, 126, 127]
  integer(int64), parameter :: step = 4294967296_int64
  integer(int64), parameter :: far(7) = [-1_int64, 0_int64, 1_int64, 2_int64, 3_int64, step + 1, step + 2]
contains
  integer function in_dense(k)
    integer, intent(in) :: k
    select case (k)
    case (1); in_dense = 1
    case (2); in_dense = 2
    case (3); in_dense = 3
    case (4); in_dense = 4
    case (5); in_dense = 5
    case (6); in_dense = 6
    case (7); in_dense = 7
    case (8); in_dense = 8
    case (9); in_dense = 9
    case default; in_dense = 0
    end select
  end function in_dense

  integer function in_holes(k)                       ! the numbers without a case go on behind the selection
    integer, intent(in) :: k
    in_holes = 0
    select case (k)
    case (-4); in_holes = 1
    case (-2); in_holes = 2
    case (1); in_holes = 3
    case (2); in_holes = 4
    case (7); in_holes = 5
    case (9); in_holes = 6
    case (10); in_holes = 7
    case (17); in_holes = 8
    end select
  end function in_holes

  integer function in_ends(k)
    integer(int8), intent(in) :: k
    select case (k)
    case (-127_int8 - 1_int8); in_ends = 1
    case (-127_int8); in_ends = 2
    case (-126_int8); in_ends = 3
    case (-125_int8); in_ends = 4
    case (124_int8); in_ends = 5
    case (125_int8); in_ends = 6
    case (126_int8); in_ends = 7
    case (127_int8); in_ends = 8
    case default; in_ends = 0
    end select
  end function in_ends

  integer function in_far(k)
    integer(int64), intent(in) :: k
    select case (k)
    case (-1_int64); in_far = 1
    case (0_int64); in_far = 2
    case (1_int64); in_far = 3
    case (2_int64); in_far = 4
    case (3_int64); in_far = 5
    case (step + 1); in_far = 6
    case (step + 2); in_far = 7
    case default; in_far = 0
    end select
  end function in_far

  integer function sum_of_rounds(first, last)        ! values that change in the cases go on into the next round
    integer, intent(in) :: first, last
    integer :: i, a, b
    a = 0
    b = 1
    do i = first, last
      select case (i)
      case (1); a = a + 1
      case (2); b = b + a
      case (3); a = a + b
      case (4); cycle
      case (5); b = 2*b
      case (6); a = a - 1
      case (8); exit
      case default; a = a + 10
      end select
      b = b + 1
    end do
    sum_of_rounds = 100*a + b
  end function sum_of_rounds
end module many_cases

program test_many_cases
  use many_cases
  implicit none
  integer :: i
  integer(int64) :: k
  do i = -300, 300
    if (in_dense(i) /= findloc(dense, i, 1)) error stop 'dense'
    if (in_holes(i) /= findloc(holes, i, 1)) error stop 'holes'
    if (abs(2*i + 1) < 256) then
      if (in_ends(int(i, int8)) /= findloc(ends, i, 1)) error stop 'ends'
    end if
    do k = -2, 2
      if (in_far(k*step + i) /= findloc(far, k*step + i, 1)) error stop 'far'
    end do
  end do
  if (in_dense(huge(1)) + in_dense(-huge(1) - 1) + in_holes(huge(1)) + in_holes(-huge(1) - 1) /= 0) error stop 'ends of the numbers'
  if (in_far(huge(step)) + in_far(-huge(step) - 1) /= 0) error stop 'ends of the long numbers'
  ! a, b behind the rounds 1 to 7: (1, 2), (1, 4), (5, 5), (5, 5), (5, 11), (4, 12), (14, 13). Round 8 ends the loop, round 0 comes first
  if (sum_of_rounds(1, 12) /= 1413) error stop 'sum of the rounds'
  if (sum_of_rounds(7, 7) /= 1002) error stop 'sum of one round'
  print '(a)', 'many cases are right'
end program test_many_cases
