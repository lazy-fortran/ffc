integer(1) :: a = 1; integer(2) :: b = 2; integer :: c = 3; integer(8) :: d = 4
integer(16) :: f = 5
real :: x = 1.5; real(8) :: y = 2.5; real(16) :: z = 3.5; logical :: l = .true.
write (*, '(5(i, "."))') a, b, c, d, f
write (*, '(5(z, "."))') a, b, c, d
write (*, '(5(o, "."))') a, b, c, d
write (*, '(3(f, "."))') x, y, z
write (*, '(3(e, "."))') x, y, z
write (*, '(3(g, "."))') x, y, z
write (*, '(3(d, "."))') x, y
write (*, '(3(l, "."))') l
write (*, 10)
10 format ('a\tb\\')
end
