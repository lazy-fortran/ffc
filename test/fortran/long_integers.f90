! Integers with 128 bits: arithmetic, bit functions, text in both directions.
program long_integers
  implicit none
  integer, parameter :: q = 16
  integer(q), parameter :: big = 170141183460469231731687303715884105727_q, p = 2_q**100
  integer(q) :: a, b, c(2) = [big, -big - 1], v
  integer(q), save :: s = 2_q**90
  integer :: i
  character(60) :: t
  a = huge(a); b = -a - 1
  print *, big, p, c, s
  print *, a == big, popcnt(a), leadz(1_q), trailz(p), leadz(p), popcnt(b), poppar(a), bit_size(a), digits(a), range(a)
  print *, ishft(1_q, 100), shiftl(3_q, 90), shifta(b, 3), shiftr(b, 3), ibset(0_q, 120), btest(p, 100), ibclr(p, 100), not(p)
  print *, iand(a, p), ior(p, 1_q), ieor(a, p)
  print *, ishftc(p, 30), mod(a, 1000_q), modulo(-a, 1000_q), abs(b + 1), sign(3_q, b)
  print *, max(a, b), min(a, b), dim(a, 5_q), ibits(p, 95, 10), merge(a, b, .true.), mvb(p)
  write (t, *) a; read (t, *) v; print *, v == a
  read (t, '(i60)') v; print *, v == a
  write (t, '(z40)') a; read (t, '(z40)') v; print *, v == a
  print *, real(p), dble(p), real(p, 16), int(1e30_16, 16), int(2.5d20, 16), nint(1.5_16), nint(2.5d10, 16)
  print *, sum([1_q, p]), product([p, 2_q]), maxval(c), minval(c), maxloc(c), a/7, a/p, 10_q**38, (-2_q)**127
  do v = p, p + 2; i = int(v - p); print *, i; end do
  print *, storage_size(a), kind(a), transfer(1.0_16, a), int(z'7fffffffffffffffffffffffffffffff', 16)
  print *, cshift(c, 1), selected_int_kind(30)
contains
  function mvb(x) result(y)
    integer(q), intent(in) :: x
    integer(q) :: y
    y = 5
    call mvbits(x, 100, 1, y, 110)
  end function
end program
