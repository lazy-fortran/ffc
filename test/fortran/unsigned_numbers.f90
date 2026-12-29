!$fo language(gnu)
! Integers without sign: operations modulo 2**bits, order, conversions, transfers. The numbers in the comparisons come from
! gfortran -funsigned, those of out_of_range from the ranges of the types (gfortran is wrong at 2**63)
program unsigned_numbers
  use, intrinsic :: iso_fortran_env, only: uint8, uint64
  implicit none
  unsigned(uint8) :: b = 200u_1, few(3)
  unsigned :: u, list(4)
  unsigned(uint64) :: c = 18446744073709551615u_8
  unsigned(16) :: q
  integer :: k, places(1)
  integer(1) :: small
  character(len=40) :: line
  integer, parameter :: folded = int((3u - 5u)/2u)

  print *, b, 1u, 1u_2, c, huge(q), folded
  print '(i5,z5,b10,o5,i5.4,g0)', b, b, b, b, b, b
  print *, c/10u, mod(c, 10u), c > 1u_8, -b, 3u - 5u, b + b, b*b
  print *, real(c, 8), real(c), int(b), int(c, 8), int(b, 1), uint(-1_1, 8), uint(-1_1), uint(1d19, 8)
  u = 4000000000u
  k = 1
  print *, u/7u, mod(u, 7u), u > 5u, u*u, shiftr(u, k), shifta(u, k), shiftl(u, k), not(u), ishft(u, -k), ishftc(u, k)
  print *, max(u, 5u), min(u, 5u), abs(u), ibset(b, 0), leadz(b), popcnt(b), 7u**3u, 3u**uint(k + 20)
  list = [1u, u, 7u, 3000000000u]
  places = maxloc(list)
  print *, maxval(list), minval(list), sum(list), places, iany(list), maxval(list(1:0)), minval(list(1:0))
  q = huge(q)
  print *, q/3u_16, mod(q, 10u_16), q > 1u_16, real(q, 8), uint(c, 16)
  select case (u)
  case (:2147483648u)
    print *, 'below'
  case (2147483649u:)
    print *, 'above'
  end select
  write (line, *) 3000000000u, 255u_1
  read (line, *) u, b
  print *, u, b
  read (line, '(i12)') u
  few = uint([1, -1, 300], 1)
  k = -1
  print *, u, few, transfer(k, u), huge(b), range(c), digits(b), umaskl(3), umaskr(3, 1)
  line = '256'
  read (line, *, iostat=k) b
  print *, k > 0
  print *, out_of_range([-129d0, -128.5d0, 127.5d0, 128d0], small), out_of_range([-1d0, -0.9d0, 255.5d0, 256d0], b)
  print *, out_of_range([-128.5d0, 127.5d0], small, .true.), out_of_range([2d0**63, 2d0**64], c), out_of_range(c, 1_8)
  do k = 1, 3
    call random_number(few(k))
  end do
  print *, kind(few), all(few <= huge(b))
  print *, selected_logical_kind(1), selected_logical_kind(9), selected_logical_kind(k + 30), selected_logical_kind(999)
end program unsigned_numbers
