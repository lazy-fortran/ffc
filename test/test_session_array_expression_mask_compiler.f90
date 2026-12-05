! fo: dispatcher
module ffc_case_test_session_array_expression_mask_compiler
    implicit none
    private
    public :: case_test_session_array_expression_mask_compiler
    interface
        subroutine case_test_session_array_expression_mask_compiler()
        end subroutine case_test_session_array_expression_mask_compiler
    end interface
end module ffc_case_test_session_array_expression_mask_compiler

subroutine case_test_session_array_expression_mask_compiler()
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_mask_expressions()) passed = .false.
    if (.not. test_size_of_expressions()) passed = .false.
    if (.not. test_runtime_shaped_operand()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: ANY, ALL, COUNT and SIZE of array expressions'

contains

    logical function test_mask_expressions()
        character(len=*), parameter :: source = &
            'program mask_expressions'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer :: a(5), m(2, 3)'//new_line('a')// &
            '    logical :: d(4)'//new_line('a')// &
            '    real :: x(2), y(3)'//new_line('a')// &
            '    a = [1, 2, 4, 8, 8]'//new_line('a')// &
            '    d = [.true., .false., .true., .true.]'//new_line('a')// &
            '    x = [1.2, 2.3]'//new_line('a')// &
            '    y = [1.0, 2.0, 3.0]'//new_line('a')// &
            '    m = 0'//new_line('a')// &
            '    print *, any(a /= [1, 2, 4, 8, 9]), all(a /= [1, 2, 4, 8, 9])'// &
            new_line('a')// &
            '    print *, any(d .neqv. [.false., .true., .true., .true.])'// &
            new_line('a')// &
            '    print *, all(shape(m) == [2, 3]), any(shape(m) /= [2, 3])'// &
            new_line('a')// &
            '    print *, any(abs(x - [1.2, 2.5]) > 1e-5)'//new_line('a')// &
            '    print *, count(y > 1.5), count(a(2:4) > 2), any(a(2:4) > 4)'// &
            new_line('a')// &
            'end program mask_expressions'

        test_mask_expressions = expect_output_matches_gfortran(source, &
            'array_expression_mask_01')
    end function test_mask_expressions

    logical function test_size_of_expressions()
        character(len=*), parameter :: source = &
            'program size_of_expressions'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer :: a(5), m(2, 3)'//new_line('a')// &
            '    real :: y(3)'//new_line('a')// &
            '    a = 1'//new_line('a')// &
            '    m = 0'//new_line('a')// &
            '    y = 1.0'//new_line('a')// &
            '    print *, size(y + 1.0), size(a(2:4)), size(m(:, 1))'// &
            new_line('a')// &
            '    print *, size(m(1, :) * 2, 1), size([y, y]), size(shape(m))'// &
            new_line('a')// &
            'end program size_of_expressions'

        test_size_of_expressions = expect_output_matches_gfortran(source, &
            'array_expression_mask_02')
    end function test_size_of_expressions

    logical function test_runtime_shaped_operand()
        character(len=*), parameter :: source = &
            'program runtime_shaped_operand'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    integer, allocatable :: b(:)'//new_line('a')// &
            '    allocate(b(3))'//new_line('a')// &
            '    b = [1, 2, 3]'//new_line('a')// &
            '    print *, any(b /= [1, 2, 3]), all(b == [1, 2, 3])'// &
            new_line('a')// &
            'end program runtime_shaped_operand'

        test_runtime_shaped_operand = expect_output_matches_gfortran(source, &
            'array_expression_mask_03')
    end function test_runtime_shaped_operand

end subroutine case_test_session_array_expression_mask_compiler
