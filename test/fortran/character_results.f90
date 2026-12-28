!$fo language(gnu)
! Texts as results of functions: lengths from arguments, from other functions and from the operands
subroutine elemental_length()
  character(2) :: w(2) = ["ab", "cd"]
  print *, "x"//w//"yy"
  print *, f("_"//w)
  print *, len(f("_"//w))
contains
  elemental function f(y) result(x)
    character(*), intent(in) :: y
    character(len(y)) :: x
    x = y
  end function
end subroutine elemental_length

subroutine elemental_longer()
  character(2) :: w(2) = ["ab", "cd"]
  print *, f(w)
  call foo(f(w))
contains
  elemental function f(y) result(x)
    character(*), intent(in) :: y
    character(len(y) + 1) :: x
    x = y//'!'
  end function
  subroutine foo(c)
    character(*), intent(in) :: c(:)
    print *, len(c), c
  end subroutine
end subroutine elemental_longer

subroutine prefix_of_allocatable()
  character(len=:), allocatable :: a1(:), a2(:)
  character(8) :: chr = "IJKLMNOP"
  a1 = ["ABCDEFGH", "abcdefgh"]
  print *, a1
  a2 = "_"//a1//chr//"_"
  print *, len(a2), a2
end subroutine prefix_of_allocatable

subroutine text_around_itself()
  character(len=:), allocatable :: a1(:)
  a1 = ["ABCDEFGH", "abcdefgh"]
  a1 = "?"//a1//"?"
  print *, a1
  a1 = adjustl(a1)
  print *, a1
end subroutine text_around_itself

subroutine results_as_arguments()
  character(2) :: w(2) = ["ab", "cd"]
  call foo(nfunc(w))
  call foo(g(w))
  call foo(nfunc("_"//w))
contains
  elemental function g(y) result(x)
    character(*), intent(in) :: y
    character(len(y) + 1) :: x
    x = y//"!"
  end function
  function nfunc(yy) result(xy)
    character(len=*), intent(in) :: yy(:)
    character(len=len(yy)) :: xy(size(yy))
    xy = yy
  end function
  subroutine foo(c)
    character(*), intent(in) :: c(:)
    print *, len(c), size(c), c
    if (any(c .ne. c(1))) print *, 'different'
  end subroutine
end subroutine results_as_arguments

subroutine length_from_argument()
  integer :: k
  k = 3
  print *, len(f(k)), f(k)
  print *, len(g(k))
  k = -2
  print *, len(f(k)), f(k), '|'
  print *, fa(2)
contains
  function f(n) result(r)
    integer, intent(in) :: n
    character(len=n) :: r
    r = 'abcdef'
  end function
  function g(n) result(r)
    integer, intent(in) :: n
    character(len=n - 5) :: r
    r = 'abcdef'
  end function
  function fa(n) result(r)
    integer, intent(in) :: n
    character(len=n) :: r(2)
    r = 'abcdef'
  end function
end subroutine length_from_argument

subroutine length_by_interface()
  call s(2)
contains
  subroutine s(x)
    integer, intent(in) :: x
    interface
      pure function f(x)
        integer, intent(in) :: x
        integer f
      end function
    end interface
    character(f(x)) :: c
    c = 'abcdefgh'
    print *, len(c), c
  end subroutine
end subroutine length_by_interface

pure function f(x)
  integer, intent(in) :: x
  integer f
  f = 2*x + 1
end function

subroutine result_length_by_interface()
  print *, t(2)
  print *, len(t(2))
contains
  function t(x) result(r)
    integer, intent(in) :: x
    interface
      pure function f(x)
        integer, intent(in) :: x
        integer f
      end function
    end interface
    character(f(x)) :: r
    r = 'abcdefgh'
  end function
end subroutine result_length_by_interface

subroutine shape_from_own_length()
  character(3) :: w(2) = ['abc', 'def']
  print *, t(2)
  if (any(t(2) /= w)) print *, 'ne'
contains
  function t(x) result(r)
    integer, intent(in) :: x
    character(x + 1) :: r
    dimension r(len(r) - 1)
    r(1) = 'abcdefgh'
    r(2) = 'def'
  end function
end subroutine shape_from_own_length

subroutine negative_length()
  if (f(-2) /= "") print *, 'no'
  if (f(2) /= "ab") print *, 'no'
  if (len(fa(-2)) /= 0) print *, 'no'
contains
  function f(n) result(r)
    integer, intent(in) :: n
    character(len=n) :: r
    r = 'abcdef'
  end function
  function fa(n) result(r)
    integer, intent(in) :: n
    character(len=n) :: r(2)
    r = 'abcdef'
  end function
end subroutine negative_length

subroutine joined_results()
  call x(3, 2)
contains
  subroutine x(i, j)
    print *, n('_'//b(i)//'x'//b(j)//'x')
    print *, '_'//b(i)
    print *, b(i)//b(j)
  end subroutine
  function b(i) result(y)
    integer i, j, k
    character(len=i) :: y(2)
    do j = 1, 2
    do k = 1, i
      y(j) (k:k) = char(96 + k)
    end do
    end do
  end function
  function n(y) result(x)
    character(*), intent(in) :: y(:)
    character(len(y)) :: x(size(y))
    x = y
  end function
end subroutine joined_results

subroutine joined_elemental()
  character(2) :: v(2) = ['ab', 'cd']
  call t(v)
contains
  subroutine t(v)
    character(*), intent(in) :: v(:)
    print *, j(v, '!?')
    print *, j('>', v)
    print *, c(v)
    print *, achar(int(c(v)))
    call k(achar(int(c(v))))
    call k(j('>', v))
  end subroutine
  pure elemental function j(l, r) result(x)
    character(*), intent(in) :: l, r
    character(len(l) + len(r)) :: x
    x = l//r
  end function
  pure elemental function c(l) result(x)
    character(*), intent(in) :: l
    integer(8) :: x
    x = int(iachar(l), 8)
  end function
  subroutine k(v)
    character(*), intent(in) :: v(:)
    print *, len(v), size(v), v
  end subroutine
end subroutine joined_elemental

module texts_in_arguments_m
contains
  function bar(i) result(yy)
    integer i
    character(len=i) :: yy(2)
    yy = 'abcdef'
  end
  elemental function func(yy) result(xy)
    character(len=*), intent(in) :: yy
    character(len=len(yy)) :: xy
    xy = yy
  end
  function nfunc(yy) result(xy)
    character(len=*), intent(in) :: yy(:)
    character(len=len(yy)) :: xy(size(yy))
    xy = yy
  end
  subroutine foo(cc)
    character(len=*), intent(in) :: cc(:)
    print *, len(cc), cc
  end
end

subroutine texts_in_arguments()
  use texts_in_arguments_m
  call foo('_'//bar(3)//'x')
  call foo(nfunc('_'//bar(3)//'x'))
  call foo(func('_'//bar(3)//'x'))
end subroutine texts_in_arguments

subroutine joined_in_output()
  character(4) :: s(2) = ['abc ', 'de  ']
  character(2) :: t = 'xy'
  character(16) :: u
  write (u, "(*(A))") '"'//s(:)//t//'"'
  print *, u
  print "(*(A))", '"'//s//t//'"'
end subroutine joined_in_output

program test
  call elemental_length()
  call elemental_longer()
  call prefix_of_allocatable()
  call text_around_itself()
  call results_as_arguments()
  call length_from_argument()
  call length_by_interface()
  call result_length_by_interface()
  call shape_from_own_length()
  call negative_length()
  call joined_results()
  call joined_elemental()
  call texts_in_arguments()
  call joined_in_output()
end program test
