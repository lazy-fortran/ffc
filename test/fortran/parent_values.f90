!$fo language(gnu)
! Structure constructors with a value of the parent type, generic names that reach a type,
! and specific procedures chosen by the kind of a dummy procedure
module families
  implicit none
  type :: root
  end type root
  type, extends(root) :: parent
    integer :: n = 1
    real :: x = 0.5
  end type parent
  type, extends(parent) :: child
    integer :: m = 2
  end type child
  interface run
    procedure run_function, run_subroutine
  end interface run
  interface assignment(=)
    module procedure from_array
  end interface
contains
  function new_parent(n) result(p)
    integer, intent(in) :: n
    type(parent) :: p
    p%n = n
    p%x = 10*n
  end function new_parent
  subroutine from_array(c, a)
    type(child), intent(inout) :: c
    integer, intent(in) :: a(:)
    c%m = size(a)
  end subroutine from_array
  subroutine run_function(f)
    interface
      function f(x)
        real, intent(in) :: x
        real :: f
      end function f
    end interface
    print *, 'function', f(2.0)
  end subroutine run_function
  subroutine run_subroutine(s)
    interface
      subroutine s(x)
        real, intent(in) :: x
      end subroutine s
    end interface
    call s(3.0)
  end subroutine run_subroutine
end module families

program parent_values
  use families
  implicit none
  type(parent) :: p
  type(child) :: c
  c = child(new_parent(5), 3)
  print *, c%n, c%x, c%m
  c = child(parent=new_parent(6), m=4)
  print *, c%n, c%x, c%m
  p = new_parent(7)
  c = child(p, 8)
  print *, c%n, c%x, c%m
  c = child(n=9)
  print *, c%n, c%x, c%m
  c = [1, 2, 3]
  print *, c%n, c%x, c%m
  call run(twice)
  call run(show)
contains
  function twice(x)
    real, intent(in) :: x
    real :: twice
    twice = 2*x
  end function twice
  subroutine show(x)
    real, intent(in) :: x
    print *, 'subroutine', x
  end subroutine show
end program parent_values
