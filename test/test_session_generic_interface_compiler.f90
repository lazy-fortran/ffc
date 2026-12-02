! fo: dispatcher
module ffc_case_test_session_generic_interface_compiler
    implicit none
    private
    public :: case_test_session_generic_interface_compiler
    interface
        subroutine case_test_session_generic_interface_compiler()
        end subroutine case_test_session_generic_interface_compiler
    end interface
end module ffc_case_test_session_generic_interface_compiler

subroutine case_test_session_generic_interface_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== generic interface compiler test ==='

    all_passed = .true.
    if (.not. test_generic_integer_specific()) all_passed = .false.
    if (.not. test_generic_real_specific()) all_passed = .false.
    if (.not. test_generic_real_result()) all_passed = .false.
    if (.not. test_generic_subroutine()) all_passed = .false.
    if (.not. test_generic_full_signature_dispatch()) all_passed = .false.
    if (.not. test_generic_rank_dispatch()) all_passed = .false.
    if (.not. test_procedure_declaration_specific()) all_passed = .false.
    if (.not. test_procedure_declaration_direct_call()) all_passed = .false.
    if (.not. test_generic_literal_actuals()) all_passed = .false.
    if (.not. test_generic_and_operator_in_procedures()) all_passed = .false.
    if (.not. test_module_use_renamed_procedure()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: generic interfaces resolve to correct specific procedures'

contains

    logical function test_generic_integer_specific()
        ! B7c: generic foo dispatches to foo_int when passed an integer.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface foo'//new_line('a')// &
            '    module procedure foo_int, foo_real'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function foo_int(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    foo_int = x + 10'//new_line('a')// &
            '  end function foo_int'//new_line('a')// &
            '  integer function foo_real(x)'//new_line('a')// &
            '    real, intent(in) :: x'//new_line('a')// &
            '    foo_real = int(x) + 20'//new_line('a')// &
            '  end function foo_real'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  integer :: n'//new_line('a')// &
            '  n = 5'//new_line('a')// &
            '  stop foo(n)'//new_line('a')// &
            'end program main'

        ! foo(5) -> foo_int(5) -> 5 + 10 = 15
        test_generic_integer_specific = expect_exit_status( &
            source, 15, scratch_path('ffc_session_generic_int'))
    end function test_generic_integer_specific

    logical function test_generic_real_specific()
        ! B7c: generic foo dispatches to foo_real when passed a real.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface foo'//new_line('a')// &
            '    module procedure foo_int, foo_real'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function foo_int(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    foo_int = x + 10'//new_line('a')// &
            '  end function foo_int'//new_line('a')// &
            '  integer function foo_real(x)'//new_line('a')// &
            '    real, intent(in) :: x'//new_line('a')// &
            '    foo_real = int(x) + 20'//new_line('a')// &
            '  end function foo_real'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  real :: r'//new_line('a')// &
            '  r = 3.0'//new_line('a')// &
            '  stop foo(r)'//new_line('a')// &
            'end program main'

        ! foo(3.0) -> foo_real(3.0) -> int(3.0) + 20 = 23
        test_generic_real_specific = expect_exit_status( &
            source, 23, scratch_path('ffc_session_generic_real'))
    end function test_generic_real_specific

    logical function test_generic_real_result()
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface add_values'//new_line('a')// &
            '    module procedure add_integers, add_reals'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function add_integers(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    add_integers = a + b'//new_line('a')// &
            '  end function add_integers'//new_line('a')// &
            '  real function add_reals(a, b)'//new_line('a')// &
            '    real, intent(in) :: a, b'//new_line('a')// &
            '    add_reals = a + b'//new_line('a')// &
            '  end function add_reals'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  stop int(add_values(5.0, 3.0))'//new_line('a')// &
            'end program main'

        test_generic_real_result = expect_exit_status( &
            source, 8, scratch_path('ffc_session_generic_real_result'))
    end function test_generic_real_result

    logical function test_generic_subroutine()
        ! B7c: generic subroutine interface dispatches by first arg type.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface print_val'//new_line('a')// &
            '    module procedure print_int, print_real'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine print_int(x, out)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    integer, intent(out) :: out'//new_line('a')// &
            '    out = x + 1'//new_line('a')// &
            '  end subroutine print_int'//new_line('a')// &
            '  subroutine print_real(x, out)'//new_line('a')// &
            '    real, intent(in) :: x'//new_line('a')// &
            '    integer, intent(out) :: out'//new_line('a')// &
            '    out = int(x) + 2'//new_line('a')// &
            '  end subroutine print_real'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  integer :: n, result'//new_line('a')// &
            '  n = 7'//new_line('a')// &
            '  call print_val(n, result)'//new_line('a')// &
            '  stop result'//new_line('a')// &
            'end program main'

        ! print_val(7, result) -> print_int(7, result) -> result = 7 + 1 = 8
        test_generic_subroutine = expect_exit_status( &
            source, 8, scratch_path('ffc_session_generic_sub'))
    end function test_generic_subroutine

    logical function test_generic_full_signature_dispatch()
        ! B7c: when two specifics share the first argument kind, dispatch uses
        ! the full signature so overloads like (integer, integer) and
        ! (integer, real) stay distinct.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface mix'//new_line('a')// &
            '    module procedure mix_ii, mix_ir'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function mix_ii(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    mix_ii = a + b + 10'//new_line('a')// &
            '  end function mix_ii'//new_line('a')// &
            '  integer function mix_ir(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a'//new_line('a')// &
            '    real(8), intent(in) :: b'//new_line('a')// &
            '    mix_ir = a + 100 + int(b)'//new_line('a')// &
            '  end function mix_ir'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  integer :: n'//new_line('a')// &
            '  real(8) :: r'//new_line('a')// &
            '  n = mix(5, 6)'//new_line('a')// &
            '  if (n /= 21) error stop 1'//new_line('a')// &
            '  n = mix(5, 6.0d0)'//new_line('a')// &
            '  if (n /= 111) error stop 2'//new_line('a')// &
            '  stop n'//new_line('a')// &
            'end program main'

        test_generic_full_signature_dispatch = expect_exit_status( &
            source, 111, scratch_path('ffc_session_generic_sig'))
    end function test_generic_full_signature_dispatch

    logical function test_generic_rank_dispatch()
        ! B7c: generic with two specifics sharing element kind but differing
        ! in rank (scalar vs array) resolves to the correct specific based on
        ! the actual argument rank, not just the kind vector.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface proc'//new_line('a')// &
            '    module procedure proc_scalar, proc_array'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function proc_scalar(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    proc_scalar = x * 10'//new_line('a')// &
            '  end function proc_scalar'//new_line('a')// &
            '  integer function proc_array(x)'//new_line('a')// &
            '    integer, intent(in) :: x(3)'//new_line('a')// &
            '    proc_array = x(1) + x(2) + x(3)'//new_line('a')// &
            '  end function proc_array'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  integer :: n, a(3)'//new_line('a')// &
            '  n = 5'//new_line('a')// &
            '  a = [1, 2, 3]'//new_line('a')// &
            '  stop proc(n) - proc(a)'//new_line('a')// &
            'end program main'

        ! proc(5) -> proc_scalar(5) -> 50
        ! proc([1,2,3]) -> proc_array([1,2,3]) -> 6
        ! exit code = 50 - 6 = 44
        test_generic_rank_dispatch = expect_exit_status( &
            source, 44, scratch_path('ffc_session_generic_rank'))
    end function test_generic_rank_dispatch

    logical function test_procedure_declaration_specific()
        ! #364 (gfortran.dg/proc_decl_5.f90): a PROCEDURE declaration statement
        ! naming an explicit interface contributes a generic specific, and the
        ! generic call resolves to it.
        character(len=*), parameter :: source = &
            'module modproc'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface bar'//new_line('a')// &
            '    procedure x'//new_line('a')// &
            '  end interface bar'//new_line('a')// &
            '  procedure(sub) :: x'//new_line('a')// &
            '  interface'//new_line('a')// &
            '    integer function sub()'//new_line('a')// &
            '    end function sub'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'end module modproc'//new_line('a')// &
            'integer function x()'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  x = 7'//new_line('a')// &
            'end function x'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use modproc'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  stop bar()'//new_line('a')// &
            'end program main'

        ! bar() -> x() -> 7
        test_procedure_declaration_specific = expect_exit_status( &
            source, 7, scratch_path('ffc_session_generic_proc_decl'))
    end function test_procedure_declaration_specific

    logical function test_procedure_declaration_direct_call()
        ! #364: a PROCEDURE declaration introduces no variable storage; the
        ! declared name calls the external procedure with that interface.
        character(len=*), parameter :: source = &
            'module modproc'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  procedure(sub) :: x'//new_line('a')// &
            '  interface'//new_line('a')// &
            '    integer function sub()'//new_line('a')// &
            '    end function sub'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'end module modproc'//new_line('a')// &
            'integer function x()'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  x = 9'//new_line('a')// &
            'end function x'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use modproc'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  stop x()'//new_line('a')// &
            'end program main'

        ! x() -> 9
        test_procedure_declaration_direct_call = expect_exit_status( &
            source, 9, scratch_path('ffc_session_generic_proc_decl_call'))
    end function test_procedure_declaration_direct_call

    logical function test_generic_literal_actuals()
        ! Character and default-real literal actuals select their specifics.
        character(len=*), parameter :: source = &
            'module gs'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface show'//new_line('a')// &
            '    module procedure show_i, show_r, show_c'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine show_i(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    print *, ''int'', x'//new_line('a')// &
            '  end subroutine show_i'//new_line('a')// &
            '  subroutine show_r(x)'//new_line('a')// &
            '    real, intent(in) :: x'//new_line('a')// &
            '    print *, ''real'', x'//new_line('a')// &
            '  end subroutine show_r'//new_line('a')// &
            '  subroutine show_c(x)'//new_line('a')// &
            '    character(*), intent(in) :: x'//new_line('a')// &
            '    print *, ''char '', x'//new_line('a')// &
            '  end subroutine show_c'//new_line('a')// &
            'end module gs'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use gs'//new_line('a')// &
            '  call show(''z'')'//new_line('a')// &
            '  call show(2.5)'//new_line('a')// &
            '  call show(''a''//''b'')'//new_line('a')// &
            '  call show(1)'//new_line('a')// &
            'end program main'

        test_generic_literal_actuals = expect_output_matches_gfortran( &
            source, 'generic_literal_actuals')
    end function test_generic_literal_actuals

    logical function test_generic_and_operator_in_procedures()
        ! Generic names and defined operators are usable inside procedure
        ! bodies: a module procedure of the defining module and an internal
        ! procedure of the using program.
        character(len=*), parameter :: source = &
            'module gop'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface swap'//new_line('a')// &
            '    module procedure swap_i, swap_r'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  interface operator(.plus.)'//new_line('a')// &
            '    module procedure plus_i'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine swap_i(a, b)'//new_line('a')// &
            '    integer, intent(inout) :: a, b'//new_line('a')// &
            '    integer :: t'//new_line('a')// &
            '    t = a; a = b; b = t'//new_line('a')// &
            '  end subroutine swap_i'//new_line('a')// &
            '  subroutine swap_r(a, b)'//new_line('a')// &
            '    real, intent(inout) :: a, b'//new_line('a')// &
            '    real :: t'//new_line('a')// &
            '    t = a; a = b; b = t'//new_line('a')// &
            '  end subroutine swap_r'//new_line('a')// &
            '  integer function plus_i(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    plus_i = a + 2*b'//new_line('a')// &
            '  end function plus_i'//new_line('a')// &
            '  subroutine show(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    integer :: y, z'//new_line('a')// &
            '    y = 1; z = 4'//new_line('a')// &
            '    call swap(y, z)'//new_line('a')// &
            '    print *, x .plus. y'//new_line('a')// &
            '  end subroutine show'//new_line('a')// &
            'end module gop'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use gop'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  call show(10)'//new_line('a')// &
            '  call run()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine run()'//new_line('a')// &
            '    integer :: i, j'//new_line('a')// &
            '    real :: x, y'//new_line('a')// &
            '    i = 1; j = 2; x = 1.5; y = 2.5'//new_line('a')// &
            '    call swap(i, j)'//new_line('a')// &
            '    call swap(x, y)'//new_line('a')// &
            '    print *, i, j, x, y, i .plus. j'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end program main'

        test_generic_and_operator_in_procedures = &
            expect_output_matches_gfortran(source, 'generic_operator_in_procedures')
    end function test_generic_and_operator_in_procedures

    logical function test_module_use_renamed_procedure()
        ! A module's USE renames are visible in its procedures, and the
        ! program may rename the same procedure to the same local name.
        character(len=*), parameter :: source = &
            'module ma'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: shared = 5'//new_line('a')// &
            '  integer, parameter :: lim = 7'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function plus_i(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    plus_i = a + b'//new_line('a')// &
            '  end function plus_i'//new_line('a')// &
            'end module ma'//new_line('a')// &
            'module mb'//new_line('a')// &
            '  use ma, only: cnt => shared, top => lim, pi => plus_i'// &
            new_line('a')// &
            '  implicit none'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine show(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    cnt = cnt + top'//new_line('a')// &
            '    print *, cnt, pi(x, 2)'//new_line('a')// &
            '  end subroutine show'//new_line('a')// &
            '  integer function twice(x)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    twice = pi(x, x)'//new_line('a')// &
            '  end function twice'//new_line('a')// &
            'end module mb'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use mb'//new_line('a')// &
            '  use ma, only: shared, pi => plus_i'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  call show(10)'//new_line('a')// &
            '  print *, shared, pi(1, 1), twice(4)'//new_line('a')// &
            'end program main'

        test_module_use_renamed_procedure = expect_output_matches_gfortran( &
            source, 'module_use_renamed_procedure')
    end function test_module_use_renamed_procedure

end subroutine case_test_session_generic_interface_compiler
