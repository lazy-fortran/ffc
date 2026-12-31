module hosts                      ! C gets internal procedures of several active calls of one host at the same time
  use, intrinsic :: iso_c_binding, only: c_double, c_funloc, c_funptr, c_int
  implicit none
  abstract interface
    function term(x, a, b, c, d, e, f, g, h, i) bind(c) result(y)
      import :: c_double, c_int
      real(c_double), value :: x
      integer(c_int), value :: a, b, c, d, e, f, g, h, i
      real(c_double) :: y
    end function term
  end interface
  interface
    subroutine keep(place, f) bind(c)
      import :: c_funptr, c_int
      integer(c_int), value :: place
      type(c_funptr), value :: f
    end subroutine keep
    subroutine call_kept(n) bind(c)
      import :: c_int
      integer(c_int), value :: n
    end subroutine call_kept
    function call_once(f) bind(c) result(y)
      import :: c_double, c_funptr
      type(c_funptr), value :: f
      real(c_double) :: y
    end function call_once
  end interface
contains
  recursive subroutine host(n, last)
    integer, intent(in) :: n, last
    integer :: own
    own = 1000*n
    call keep(int(n, c_int), c_funloc(add))
    if (n < last) then
      call host(n + 1, last)
    else
      call call_kept(int(last + 1, c_int))
    end if
  contains
    function add(x, a, b, c, d, e, f, g, h, i) bind(c) result(y)
      real(c_double), value :: x
      integer(c_int), value :: a, b, c, d, e, f, g, h, i
      real(c_double) :: y
      y = own + x + a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i
    end function add
  end subroutine host

  recursive function total(n) result(t)                ! more hosts than there are places for them
    integer, intent(in) :: n
    real(c_double) :: t
    t = 0
    if (n > 0) t = total(n - 1)
    t = t + call_once(c_funloc(mine))
  contains
    function mine(x, a, b, c, d, e, f, g, h, i) bind(c) result(y)
      real(c_double), value :: x
      integer(c_int), value :: a, b, c, d, e, f, g, h, i
      real(c_double) :: y
      y = n + x + a + b + c + d + e + f + g + h + i
    end function mine
  end function total
end module hosts

program recursive_callbacks
  use hosts, only: host, total
  implicit none
  call host(0, 5)
  print '(a, f0.1)', 'total ', total(400)
end program recursive_callbacks
