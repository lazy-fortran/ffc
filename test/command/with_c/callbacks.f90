subroutine helper(x, r)
    integer, intent(in) :: x
    integer, intent(out) :: r
    r = 2 * x
end subroutine
subroutine capply(f, k, r) bind(c)
    use iso_c_binding, only: c_int
    implicit none
    interface
        function f(i) bind(c) result(j)
            import :: c_int
            integer(c_int), value :: i
            integer(c_int) :: j
        end function
    end interface
    integer(c_int), value :: k
    integer(c_int), intent(out) :: r
    print *, 'in', k
    r = f(k)
end subroutine
subroutine twice(x, r) bind(c)
    use iso_c_binding, only: c_int
    integer(c_int), value :: x
    integer(c_int), intent(out) :: r
    interface
        subroutine helper(x, r)
            integer, intent(in) :: x
            integer, intent(out) :: r
        end subroutine
    end interface
    print *, 'in2', x
    call helper(x, r)
end subroutine
subroutine cmcall(f, k, r) bind(c)
    use iso_c_binding, only: c_int
        interface
            subroutine f() bind(c)
            end subroutine
        end interface
        integer(c_int), value :: k
        integer(c_int), intent(out) :: r
    print *, 'in3', k
        call f()
        r = k
end subroutine
subroutine apply(f, g, x, r)
    external :: f
    integer, external :: g
    integer :: x, r, t
    call f(x, t)
    call f(t, r)
    r = r + g(x)
end subroutine
module unlabelled
    use iso_c_binding
    implicit none
    interface
        subroutine keep(f) bind(c)
            import :: c_funptr
            type(c_funptr), value :: f
        end subroutine
        function is_own_address(f) result(r) bind(c)
            import :: c_funptr, c_int
            type(c_funptr), value :: f
            integer(c_int) :: r
        end function
        subroutine a_number() bind(c)                ! data of C, of which only the address is taken
        end subroutine
        function next_letter(c) result(r) bind(c)
            import :: c_char
            character(kind=c_char), value :: c
            character(kind=c_char) :: r
        end function
    end interface
contains
    integer(c_int) function one(i) bind(c, name='')
        integer(c_int), value :: i
        one = i + 1
    end function
    integer(c_int) function two(i) bind(c, name='')
        integer(c_int), value :: i
        two = i + 2
    end function
    integer(c_int) function value_of(f)
        type(c_funptr), intent(in) :: f
        integer(c_int), pointer :: number
        call c_f_pointer(transfer(f, c_null_ptr), number)
        value_of = number
    end function
    function previous_letter(c) result(r) bind(c)
        character(kind=c_char), value :: c
        character(kind=c_char) :: r
        r = achar(iachar(c) - 1)
    end function
end module
program p
 use unlabelled
 interface
  subroutine go() bind(c)
  end subroutine
 end interface
 call go()
 call keep(c_funloc(one))
 call keep(c_funloc(two))
 print *, 'address', is_own_address(c_funloc(is_own_address)), value_of(c_funloc(a_number))
 print *, next_letter('a')//next_letter('x')
end program
