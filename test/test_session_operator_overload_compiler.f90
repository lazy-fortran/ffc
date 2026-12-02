! fo: dispatcher
module ffc_case_test_session_operator_overload_compiler
    implicit none
    private
    public :: case_test_session_operator_overload_compiler
    interface
        subroutine case_test_session_operator_overload_compiler()
        end subroutine case_test_session_operator_overload_compiler
    end interface
end module ffc_case_test_session_operator_overload_compiler

subroutine case_test_session_operator_overload_compiler()
    use ffc_test_support, only: expect_exit_status, expect_output, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== operator overload compiler test ==='

    all_passed = .true.
    if (.not. test_named_integer_operator()) all_passed = .false.
    if (.not. test_named_real_operator()) all_passed = .false.
    if (.not. test_unary_operator()) all_passed = .false.
    if (.not. test_logical_operator()) all_passed = .false.
    if (.not. test_overloaded_assignment()) all_passed = .false.
    if (.not. test_print_real_operator_result()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: user-defined operators and assignment dispatch to specifics'

contains

    logical function test_named_integer_operator()
        ! interface operator(.myadd.) routes `a .myadd. b` to myadd(a, b).
        character(len=*), parameter :: source = &
            'module opm'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface operator(.myadd.)'//new_line('a')// &
            '    module procedure myadd'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function myadd(a, b)'//new_line('a')// &
            '    integer, intent(in) :: a, b'//new_line('a')// &
            '    myadd = a + b + 100'//new_line('a')// &
            '  end function myadd'//new_line('a')// &
            'end module opm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use opm'//new_line('a')// &
            '  integer :: r'//new_line('a')// &
            '  r = 3 .myadd. 4'//new_line('a')// &
            '  stop r'//new_line('a')// &
            'end program main'

        ! 3 .myadd. 4 -> 3 + 4 + 100 = 107
        test_named_integer_operator = expect_exit_status( &
            source, 107, '/tmp/ffc_session_op_named_int')
    end function test_named_integer_operator

    logical function test_named_real_operator()
        ! A real(dp) named operator must produce the same value as a plain call.
        character(len=*), parameter :: source = &
            'module dm'//new_line('a')// &
            '  use, intrinsic :: iso_fortran_env, only: dp => real64'// &
            new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface operator(.scaledsum.)'//new_line('a')// &
            '    module procedure scaled_sum'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real(dp) function scaled_sum(a, b)'//new_line('a')// &
            '    real(dp), intent(in) :: a, b'//new_line('a')// &
            '    scaled_sum = (a + b) * 2.0_dp'//new_line('a')// &
            '  end function scaled_sum'//new_line('a')// &
            'end module dm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use dm'//new_line('a')// &
            '  use, intrinsic :: iso_fortran_env, only: dp => real64'// &
            new_line('a')// &
            '  real(dp) :: r'//new_line('a')// &
            '  r = 1.5_dp .scaledsum. 2.5_dp'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main'

        ! (1.5 + 2.5) * 2 = 8.0; stdout matches gfortran's list-directed form.
        test_named_real_operator = expect_output( &
            source, '   8.0000000000000000     '//new_line('a'), &
            '/tmp/ffc_session_op_named_real')
    end function test_named_real_operator

    logical function test_unary_operator()
        ! A defined unary operator carries only its right operand in the AST;
        ! the result must agree with the procedure's one-argument semantics.
        character(len=*), parameter :: source = &
            'module um'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface operator(.none.)'//new_line('a')// &
            '    module procedure none_of'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  logical function none_of(a) result(c)'//new_line('a')// &
            '    logical, intent(in) :: a'//new_line('a')// &
            '    c = .not. a'//new_line('a')// &
            '  end function none_of'//new_line('a')// &
            'end module um'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use um, only: operator(.none.)'//new_line('a')// &
            '  print *, .none. .true.'//new_line('a')// &
            'end program main'

        test_unary_operator = expect_output( &
            source, ' F'//new_line('a'), '/tmp/ffc_session_op_unary')
    end function test_unary_operator

    logical function test_logical_operator()
        ! A symbolic operator may return LOGICAL and be used both as a value
        ! and as an IF condition. The expected output is from gfortran.
        character(len=*), parameter :: source = &
            'module lm'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  interface operator(/)'//new_line('a')// &
            '    module procedure divide_flags'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  logical function divide_flags(a, b) result(c)'//new_line('a')// &
            '    logical, intent(in) :: a, b'//new_line('a')// &
            '    c = a .and. .not. b'//new_line('a')// &
            '  end function divide_flags'//new_line('a')// &
            'end module lm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use lm, only: operator(/)'//new_line('a')// &
            '  if (.true. / .false.) then'//new_line('a')// &
            '    print *, .true. / .false.'//new_line('a')// &
            '  else'//new_line('a')// &
            '    print *, .false.'//new_line('a')// &
            '  end if'//new_line('a')// &
            'end program main'

        test_logical_operator = expect_output( &
            source, ' T'//new_line('a'), '/tmp/ffc_session_op_logical')
    end function test_logical_operator

    logical function test_overloaded_assignment()
        ! interface assignment(=) routes `x = rhs` to assign_doubled(x, rhs).
        ! The left-hand side is a derived type: F2018 C1503 forbids redefining
        ! an assignment that is already defined intrinsically, so an
        ! integer = integer defined assignment would not be conforming.
        character(len=*), parameter :: source = &
            'module am'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: box_t'//new_line('a')// &
            '    integer :: val = 0'//new_line('a')// &
            '  end type box_t'//new_line('a')// &
            '  interface assignment(=)'//new_line('a')// &
            '    module procedure assign_doubled'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine assign_doubled(lhs, rhs)'//new_line('a')// &
            '    type(box_t), intent(out) :: lhs'//new_line('a')// &
            '    integer, intent(in) :: rhs'//new_line('a')// &
            '    lhs%val = rhs * 2'//new_line('a')// &
            '  end subroutine assign_doubled'//new_line('a')// &
            'end module am'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use am'//new_line('a')// &
            '  type(box_t) :: x'//new_line('a')// &
            '  x = 21'//new_line('a')// &
            '  stop x%val'//new_line('a')// &
            'end program main'

        ! x = 21 dispatches to assign_doubled -> 21 * 2 = 42
        test_overloaded_assignment = expect_exit_status( &
            source, 42, '/tmp/ffc_session_op_assignment')
    end function test_overloaded_assignment

    logical function test_print_real_operator_result()
        ! A real defined-operator result printed directly keeps its real kind.
        character(len=*), parameter :: source = &
            'module vm'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type v2'//new_line('a')// &
            '    real :: x, y'//new_line('a')// &
            '  end type v2'//new_line('a')// &
            '  interface operator(.dot.)'//new_line('a')// &
            '    module procedure vdot'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  interface operator(.ddot.)'//new_line('a')// &
            '    module procedure vddot'//new_line('a')// &
            '  end interface'//new_line('a')// &
            'contains'//new_line('a')// &
            '  real function vdot(a, b)'//new_line('a')// &
            '    type(v2), intent(in) :: a, b'//new_line('a')// &
            '    vdot = a%x*b%x + a%y*b%y'//new_line('a')// &
            '  end function vdot'//new_line('a')// &
            '  double precision function vddot(a, b)'//new_line('a')// &
            '    type(v2), intent(in) :: a, b'//new_line('a')// &
            '    vddot = dble(a%x)*b%x + dble(a%y)*b%y + 0.25d0'//new_line('a')// &
            '  end function vddot'//new_line('a')// &
            'end module vm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use vm'//new_line('a')// &
            '  type(v2) :: a, b'//new_line('a')// &
            '  a = v2(1.0, 2.0)'//new_line('a')// &
            '  b = v2(3.0, 4.0)'//new_line('a')// &
            '  print *, a .dot. b'//new_line('a')// &
            '  print *, a .ddot. b'//new_line('a')// &
            'end program main'

        test_print_real_operator_result = expect_output_matches_gfortran( &
            source, 'op_print_real')
    end function test_print_real_operator_result

end subroutine case_test_session_operator_overload_compiler
