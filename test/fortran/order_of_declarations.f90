subroutine s(a, n, x, y)
double precision, intent(in) :: a(:)
integer, intent(in) :: n
integer :: w(n+1)
character(len=n) :: c
double precision, intent(inout) :: x(ubound(w, 1))
double precision, intent(inout) :: y(len(c))
integer, save :: k = 0
k = k + 1
x(1) = k
y(1) = 10 * k
end subroutine
program t
interface
subroutine s(a, n, x, y)
double precision, intent(in) :: a(:)
integer, intent(in) :: n
integer :: w(n+1)
character(len=n) :: c
double precision, intent(inout) :: x(ubound(w, 1))
double precision, intent(inout) :: y(len(c))
end subroutine
end interface
 double precision :: x(4), y(3), z(2)
 x = 0; y = 0; z = 0
 call s(z, 3, x, y)
 print *, x, y
end program
