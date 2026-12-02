! fo: dispatcher
module ffc_case_test_session_module_derived_arg_compiler
    implicit none
    private
    public :: case_test_session_module_derived_arg_compiler
    interface
        subroutine case_test_session_module_derived_arg_compiler()
        end subroutine case_test_session_module_derived_arg_compiler
    end interface
end module ffc_case_test_session_module_derived_arg_compiler

subroutine case_test_session_module_derived_arg_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    print *, '=== direct session module derived-type argument compiler test ==='

    if (.not. test_subroutine_derived_args()) stop 1
    if (.not. test_function_derived_result()) stop 1
    if (.not. test_derived_arg_output()) stop 1
    if (.not. test_i64_derived_component()) stop 1

    print *, 'PASS: module derived-type arguments lower through direct LIRIC'

contains

    ! A module subroutine taking module-defined derived dummies (intent in/out)
    ! and writing component results back through the out dummy.
    logical function test_subroutine_derived_args()
        character(len=*), parameter :: source = &
            'module vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: vector'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  end type vector'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine addvec(a, b, c)'//new_line('a')// &
            '    type(vector), intent(in) :: a'//new_line('a')// &
            '    type(vector), intent(in) :: b'//new_line('a')// &
            '    type(vector), intent(out) :: c'//new_line('a')// &
            '    c%x = a%x + b%x'//new_line('a')// &
            '    c%y = a%y + b%y'//new_line('a')// &
            '  end subroutine addvec'//new_line('a')// &
            'end module vecmod'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(vector) :: p, q, r'//new_line('a')// &
            '  p%x = 1'//new_line('a')// &
            '  p%y = 2'//new_line('a')// &
            '  q%x = 10'//new_line('a')// &
            '  q%y = 20'//new_line('a')// &
            '  call addvec(p, q, r)'//new_line('a')// &
            '  stop r%x + r%y'//new_line('a')// &
            'end program main'

        ! 11 + 22 = 33.
        test_subroutine_derived_args = expect_exit_status( &
            source, 33, scratch_path('ffc_module_derived_arg_sub_test'))
    end function test_subroutine_derived_args

    ! A module function returning a module-defined derived type, called and its
    ! components read back in the program.
    logical function test_function_derived_result()
        character(len=*), parameter :: source = &
            'module vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: vector'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  end type vector'//new_line('a')// &
            'contains'//new_line('a')// &
            '  function addvec(a, b) result(c)'//new_line('a')// &
            '    type(vector), intent(in) :: a'//new_line('a')// &
            '    type(vector), intent(in) :: b'//new_line('a')// &
            '    type(vector) :: c'//new_line('a')// &
            '    c%x = a%x + b%x'//new_line('a')// &
            '    c%y = a%y + b%y'//new_line('a')// &
            '  end function addvec'//new_line('a')// &
            'end module vecmod'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(vector) :: p, q, r'//new_line('a')// &
            '  p%x = 3'//new_line('a')// &
            '  p%y = 4'//new_line('a')// &
            '  q%x = 30'//new_line('a')// &
            '  q%y = 40'//new_line('a')// &
            '  r = addvec(p, q)'//new_line('a')// &
            '  stop r%x + r%y'//new_line('a')// &
            'end program main'

        ! 33 + 44 = 77.
        test_function_derived_result = expect_exit_status( &
            source, 77, scratch_path('ffc_module_derived_arg_fn_test'))
    end function test_function_derived_result

    ! Confirm the stdout of a module subroutine that prints a derived result.
    logical function test_derived_arg_output()
        character(len=*), parameter :: source = &
            'module vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: vector'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  end type vector'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine addvec(a, b, c)'//new_line('a')// &
            '    type(vector), intent(in) :: a'//new_line('a')// &
            '    type(vector), intent(in) :: b'//new_line('a')// &
            '    type(vector), intent(out) :: c'//new_line('a')// &
            '    c%x = a%x + b%x'//new_line('a')// &
            '    c%y = a%y + b%y'//new_line('a')// &
            '  end subroutine addvec'//new_line('a')// &
            'end module vecmod'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use vecmod'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(vector) :: p, q, r'//new_line('a')// &
            '  p%x = 1'//new_line('a')// &
            '  p%y = 2'//new_line('a')// &
            '  q%x = 10'//new_line('a')// &
            '  q%y = 20'//new_line('a')// &
            '  call addvec(p, q, r)'//new_line('a')// &
            '  print *, r%x, r%y'//new_line('a')// &
            'end program main'

        test_derived_arg_output = expect_output( &
            source, '          11          22'//new_line('a'), &
            scratch_path('ffc_module_derived_arg_out_test'))
    end function test_derived_arg_output

    logical function test_i64_derived_component()
        ! A module function reading an integer(8) component exercises the
        ! two-slot derived layout and the i64 component-load path.
        character(len=*), parameter :: source = &
            'module bits_mod'//new_line('a')// &
            '  type :: bitset_type'//new_line('a')// &
            '    integer(8) :: num_bits'//new_line('a')// &
            '  end type bitset_type'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine check_bits(self)'//new_line('a')// &
            '    type(bitset_type), intent(in) :: self'//new_line('a')// &
            '    if (self%num_bits /= 42_8) error stop 1'//new_line('a')// &
            '  end subroutine check_bits'//new_line('a')// &
            'end module bits_mod'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use bits_mod'//new_line('a')// &
            '  type(bitset_type) :: value'//new_line('a')// &
            '  value%num_bits = 42_8'//new_line('a')// &
            '  call check_bits(value)'//new_line('a')// &
            'end program main'

        test_i64_derived_component = expect_exit_status( &
            source, 0, scratch_path('ffc_module_i64_derived_component_test'))
    end function test_i64_derived_component

end subroutine case_test_session_module_derived_arg_compiler
