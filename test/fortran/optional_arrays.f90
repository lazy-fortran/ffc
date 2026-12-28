!$fo language(gnu)
! Optional arrays and texts that are passed on, absent or present
subroutine passed_on()
  call s()
contains
  subroutine s(a)
    integer, optional :: a(:)
    call t(a)
    call u(a)
  end
  subroutine t(a)
    integer, optional :: a(:)
    print *, present(a)
  end
  subroutine u(a)
    integer, optional :: a(5)
    print *, present(a)
    call t(a)
  end
end subroutine passed_on

subroutine elemental()
  integer, allocatable :: b
  print *, gg([1., 2.], b)
  allocate (b); b = 3
  print *, gg([1., 2.], b)
contains
  elemental real function gg(a, b)
    real, intent(in) :: a
    integer, intent(in), optional :: b
    gg = a
    if (present(b)) gg = a*b
  end function
end subroutine elemental

subroutine elemental_with_arrays()
  call s()
  call s([1, 2])
contains
  subroutine s(a)
    integer, optional :: a(:)
    print *, f(a, [3, 4])
  end subroutine
  elemental integer function f(a, b)
    integer, intent(in), optional :: a
    integer, intent(in) :: b
    f = b
    if (present(a)) f = a + b
  end function
end subroutine elemental_with_arrays

subroutine lengths()
  print *, k()
  print *, k("xa")
  print *, e()
  print *, e(["xa", "yb"])
  print *, n(2)
  print *, n(2, ["xa", "yb"])
  print *, r(), r("xa"), r(["xa", "yb"])
  print *, z(), z(["xa", "yb"])
  print *, s(), s(["xa", "yb"])
contains
  integer function k(s)
    character(*), intent(in), optional :: s
    k = -1
    if (present(s)) k = merge(len(s), -2, s(1:1) == "x")
  end function
  integer function e(s)
    character(*), intent(in), optional :: s(2)
    e = -1
    if (present(s)) e = len(s)
  end function
  integer function n(m, s)
    integer, value :: m
    character(*), intent(in), optional :: s(m)
    n = -1
    if (present(s)) n = len(s)
  end function
  integer function z(s)
    character(*), intent(in), optional :: s(*)
    z = -1
    if (present(s)) z = len(s)
  end function
  integer function s(t)
    character(*), intent(in), optional :: t(:)
    s = -1
    if (present(t)) s = len(t)
  end function
  integer function r(s)
    character(*), intent(in), optional :: s(..)
    r = -1
    if (present(s)) r = len(s)
  end function
end subroutine lengths

subroutine broadcast()
  call s(3)
contains
  subroutine s(i, st)
    integer i
    integer, optional, intent(out) :: st
    call co_broadcast(i, 1, st)
    print *, i
  end
end subroutine broadcast

program test
  call passed_on()
  call elemental()
  call elemental_with_arrays()
  call lengths()
  call broadcast()
end program test
