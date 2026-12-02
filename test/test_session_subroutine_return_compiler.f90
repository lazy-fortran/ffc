! fo: dispatcher
module ffc_case_test_session_subroutine_return_compiler
    implicit none
    private
    public :: case_test_session_subroutine_return_compiler
    interface
        subroutine case_test_session_subroutine_return_compiler()
        end subroutine case_test_session_subroutine_return_compiler
    end interface
end module ffc_case_test_session_subroutine_return_compiler

subroutine case_test_session_subroutine_return_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, &
        expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  integer :: x'//new_line('a')// &
        '  x = 0'//new_line('a')// &
        '  call maybe_set(1, x)'//new_line('a')// &
        '  call maybe_set(0, x)'//new_line('a')// &
        '  stop x'//new_line('a')// &
        'contains'//new_line('a')// &
        '  subroutine maybe_set(skip, target)'//new_line('a')// &
        '    integer, intent(in) :: skip'//new_line('a')// &
        '    integer, intent(inout) :: target'//new_line('a')// &
        '    if (skip == 1) then'//new_line('a')// &
        '      return'//new_line('a')// &
        '    else'//new_line('a')// &
        '      target = target + 7'//new_line('a')// &
        '    end if'//new_line('a')// &
        '  end subroutine maybe_set'//new_line('a')// &
        'end program main'

    print *, '=== subroutine early-return compiler test ==='

    if (.not. expect_exit_status(source, 7, &
        scratch_path('ffc_session_subr_return_test'))) stop 1

    ! ENTRY points of a module and an external subroutine, one with a dummy
    ! the host lacks; execution falls through a later ENTRY statement.
    if (.not. expect_output_matches_gfortran( &
        'module ment'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        'contains'//new_line('a')// &
        '  subroutine scale(x, n)'//new_line('a')// &
        '    real, intent(inout) :: x'//new_line('a')// &
        '    integer, intent(in) :: n'//new_line('a')// &
        '    integer :: k'//new_line('a')// &
        '    x = x * n'//new_line('a')// &
        '    return'//new_line('a')// &
        '  entry shift(x)'//new_line('a')// &
        '    x = x + 1.0'//new_line('a')// &
        '  entry report(x)'//new_line('a')// &
        '    print *, ''x ='', x'//new_line('a')// &
        '  end subroutine scale'//new_line('a')// &
        'end module ment'//new_line('a')// &
        'program main'//new_line('a')// &
        '  use ment'//new_line('a')// &
        '  implicit none'//new_line('a')// &
        '  real :: v'//new_line('a')// &
        '  integer :: m'//new_line('a')// &
        '  v = 2.0'//new_line('a')// &
        '  call scale(v, 3)'//new_line('a')// &
        '  print *, v'//new_line('a')// &
        '  call shift(v)'//new_line('a')// &
        '  call report(v)'//new_line('a')// &
        '  call twice(4, m)'//new_line('a')// &
        '  print *, m'//new_line('a')// &
        '  call half(10, m)'//new_line('a')// &
        '  print *, m'//new_line('a')// &
        'end program main'//new_line('a')// &
        'subroutine twice(a, b)'//new_line('a')// &
        '  integer :: a, b, c'//new_line('a')// &
        '  b = 2 * a'//new_line('a')// &
        '  return'//new_line('a')// &
        'entry half(c, b)'//new_line('a')// &
        '  b = c / 2'//new_line('a')// &
        'end subroutine twice', &
        'subroutine_entry')) stop 1

    print *, 'PASS: subroutine early return lowers through direct LIRIC session'
end subroutine case_test_session_subroutine_return_compiler
