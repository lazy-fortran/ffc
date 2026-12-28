subroutine add(n, x, total)
  integer, intent(in) :: n
  double precision, intent(in) :: x
  double precision, intent(out) :: total
  total = n + x
end subroutine add

double precision function twice_as_much(x)
  double precision, intent(in) :: x
  twice_as_much = 2*x
end function twice_as_much

subroutine show(text, n)
  character(len=*), intent(in) :: text
  integer, intent(in) :: n
  if (text /= 'from C' .or. n /= 2) stop 2
end subroutine show
