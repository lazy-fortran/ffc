! fo: dispatcher
module ffc_case_test_session_elemental_operands_compiler
    implicit none
    private
    public :: case_test_session_elemental_operands_compiler
    interface
        subroutine case_test_session_elemental_operands_compiler()
        end subroutine case_test_session_elemental_operands_compiler
    end interface
end module ffc_case_test_session_elemental_operands_compiler

subroutine case_test_session_elemental_operands_compiler()
    use ffc_test_support, only: expect_error_contains, &
        expect_output_matches_gfortran, scratch_path
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_parameter_initializers()) passed = .false.
    if (.not. test_elemental_print_and_masks()) passed = .false.
    if (.not. test_zero_mod_divisor()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: constructors and sections as elemental operands'

contains

    logical function test_parameter_initializers()
        character(len=*), parameter :: source = &
            'program parameter_initializers'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, parameter :: a(3) = ibits([10, 20, 30], 2, 2)'// &
            new_line('a')// &
            '    integer(8), parameter :: b(3) = modulo([11_8, -2_8, 31_8], 2_8)'// &
            new_line('a')// &
            '    real, parameter :: c(3) = scale([1.0, 21.0, 13.0], 2)'// &
            new_line('a')// &
            '    integer :: d(3) = ior([5, 8, 9], [8, 5, 2])'//new_line('a')// &
            '    print *, a'//new_line('a')// &
            '    print *, b'//new_line('a')// &
            '    print *, c'//new_line('a')// &
            '    print *, d'//new_line('a')// &
            'end program parameter_initializers'

        test_parameter_initializers = expect_output_matches_gfortran(source, &
            'elemental_operands_01')
    end function test_parameter_initializers

    logical function test_elemental_print_and_masks()
        character(len=*), parameter :: source = &
            'program elemental_print_and_masks'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer :: p(3), q(3), x(4), n'//new_line('a')// &
            '    logical :: flags(2)'//new_line('a')// &
            '    real :: r(3)'//new_line('a')// &
            '    p = [5, 8, 9]'//new_line('a')// &
            '    q = [8, 5, 2]'//new_line('a')// &
            '    x = [10, 20, 30, 40]'//new_line('a')// &
            '    flags = [.true., .true.]'//new_line('a')// &
            '    r = [1.0, 0.0, 1.0]'//new_line('a')// &
            '    print *, ior(p, q), not(p), dim(p, q)'//new_line('a')// &
            '    print *, total(x)'//new_line('a')// &
            '    if (any(flags .neqv. [.true., .false.])) print *, 1'// &
            new_line('a')// &
            '    if (any(abs(r - [1.0, 0.0, 1.5]) > 1e-5)) print *, 2'// &
            new_line('a')// &
            '    n = size(x)'//new_line('a')// &
            '    if (n > 3) then'//new_line('a')// &
            '        print *, count(p > [1, 8, 3])'//new_line('a')// &
            '    else'//new_line('a')// &
            '        print *, any(p /= [5, 8, 9])'//new_line('a')// &
            '    end if'//new_line('a')// &
            '    print *, n'//new_line('a')// &
            'contains'//new_line('a')// &
            '    integer function total(a)'//new_line('a')// &
            '        integer, intent(in) :: a(:)'//new_line('a')// &
            '        total = a(1) + a(2)'//new_line('a')// &
            '    end function total'//new_line('a')// &
            'end program elemental_print_and_masks'

        test_elemental_print_and_masks = expect_output_matches_gfortran(source, &
            'elemental_operands_02')
    end function test_elemental_print_and_masks

    logical function test_zero_mod_divisor()
        character(len=*), parameter :: source = &
            'program zero_mod_divisor'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer :: b = count(mod([2, 3], 0) == 0)'//new_line('a')// &
            '    print *, b'//new_line('a')// &
            'end program zero_mod_divisor'

        test_zero_mod_divisor = expect_error_contains(source, &
            'shall not be zero', scratch_path('ffc_elemental_zero_mod'))
    end function test_zero_mod_divisor

end subroutine case_test_session_elemental_operands_compiler
