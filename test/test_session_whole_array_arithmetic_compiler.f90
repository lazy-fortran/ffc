! fo: dispatcher
module ffc_case_test_session_whole_array_arithmetic_compiler
    implicit none
    private
    public :: case_test_session_whole_array_arithmetic_compiler
    interface
        subroutine case_test_session_whole_array_arithmetic_compiler()
        end subroutine case_test_session_whole_array_arithmetic_compiler
    end interface
end module ffc_case_test_session_whole_array_arithmetic_compiler

subroutine case_test_session_whole_array_arithmetic_compiler()
    use ffc_test_support, only: scratch_path, expect_output, &
        expect_output_matches_gfortran
    implicit none
    save

    print *, '=== direct session whole-array arithmetic compiler test ==='
    if (.not. test_rank2_whole_array_arithmetic()) stop 1
    if (.not. test_mixed_kind_whole_array_expressions()) stop 1
    if (.not. test_large_constant_shape_arrays()) stop 1
    if (.not. test_mixed_kind_print_in_procedure()) stop 1
    print *, 'PASS: whole-array copy and elemental arithmetic lower through direct LIRIC'

contains

    logical function test_rank2_whole_array_arithmetic()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(0:1, 2:3)'//new_line('a')// &
            '  integer :: b(0:1, 2:3)'//new_line('a')// &
            '  integer :: c(0:1, 2:3)'//new_line('a')// &
            '  integer :: d(0:1, 2:3)'//new_line('a')// &
            '  integer :: e(0:1, 2:3)'//new_line('a')// &
            '  integer :: f(0:1, 2:3)'//new_line('a')// &
            '  a = [1, 2, 3, 4]'//new_line('a')// &
            '  b = [5, 6, 7, 8]'//new_line('a')// &
            '  c = a + b'//new_line('a')// &
            '  d = a - b'//new_line('a')// &
            '  e = a * b'//new_line('a')// &
            '  f = c'//new_line('a')// &
            '  print *, c(0, 2) + c(1, 2) + c(0, 3) + c(1, 3) + &'//new_line('a')// &
            '            d(0, 2) + d(1, 2) + d(0, 3) + d(1, 3) + &'//new_line('a')// &
            '            e(0, 2) + e(1, 2) + e(0, 3) + e(1, 3) + &'//new_line('a')// &
            '            f(0, 2) + f(1, 2) + f(0, 3) + f(1, 3)'//new_line('a')// &
            'end program main'

        test_rank2_whole_array_arithmetic = expect_output( &
            source, '         126'//new_line('a'), &
            scratch_path('ffc_session_whole_array_arithmetic_test'))
    end function test_rank2_whole_array_arithmetic

    logical function test_mixed_kind_whole_array_expressions()
        ! Each operation runs in its own type and the result is converted:
        ! integer division stays integer, real-to-integer truncates, and an
        ! integer array assigned to a real array keeps its values.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a(2,2) = reshape([1,-2,3,4], [2,2])'//new_line('a')// &
            '  real :: x(2,2), y(3) = [1.6, -2.5, 3.4]'//new_line('a')// &
            '  double precision :: d(3)'//new_line('a')// &
            '  integer :: k(3)'//new_line('a')// &
            '  x = a'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            '  x = a / 2'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            '  x = real(a) / 2 + 0.25'//new_line('a')// &
            '  print *, x'//new_line('a')// &
            '  k = y * 2'//new_line('a')// &
            '  print *, k'//new_line('a')// &
            '  k = int(y)'//new_line('a')// &
            '  print *, k'//new_line('a')// &
            '  d = dble(k) / 4'//new_line('a')// &
            '  print *, d'//new_line('a')// &
            '  print *, a / 2.0, real(k)'//new_line('a')// &
            'end program main'
        test_mixed_kind_whole_array_expressions = expect_output(source, &
            '   1.00000000      -2.00000000       3.00000000       4.00000000    '// &
            new_line('a')// &
            '   0.00000000      -1.00000000       1.00000000       2.00000000    '// &
            new_line('a')// &
            '  0.750000000     -0.750000000       1.75000000       2.25000000    '// &
            new_line('a')// &
            '           3          -5           6'//new_line('a')// &
            '           1          -2           3'//new_line('a')// &
            '  0.25000000000000000      -0.50000000000000000       '// &
            '0.75000000000000000     '//new_line('a')// &
            '  0.500000000      -1.00000000       1.50000000       2.00000000'// &
            '       1.00000000      -2.00000000       3.00000000    '//new_line('a'), &
            scratch_path('ffc_session_whole_array_mixed_kind_test'))
    end function test_mixed_kind_whole_array_expressions

    logical function test_large_constant_shape_arrays()
        ! Elementwise assignment over constant shapes is a loop, so 200000
        ! elements compile like 2 and every element is assigned.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: a(200000), b(200000)'//new_line('a')// &
            '  integer :: k(200000)'//new_line('a')// &
            '  a = 1.5'//new_line('a')// &
            '  b = 2.0*a + 1.0'//new_line('a')// &
            '  k = int(b) - 1'//new_line('a')// &
            '  print *, b(1), b(200000), k(7)'//new_line('a')// &
            'end program main'
        test_large_constant_shape_arrays = expect_output(source, &
            '   4.00000000       4.00000000               3'//new_line('a'), &
            scratch_path('ffc_session_whole_array_large_test'))
    end function test_large_constant_shape_arrays

    logical function test_mixed_kind_print_in_procedure()
        ! j + 0.5 runs through a real-typed view of j. The operand j must
        ! still load as the integer array, not through that view.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  call sub()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine sub()'//new_line('a')// &
            '    real :: s(3)'//new_line('a')// &
            '    integer :: j(3)'//new_line('a')// &
            '    j = [7, 8, 9]'//new_line('a')// &
            '    s = j - 1'//new_line('a')// &
            '    print *, s / 2'//new_line('a')// &
            '    print *, j + 0.5'//new_line('a')// &
            '    print *, j'//new_line('a')// &
            '  end subroutine sub'//new_line('a')// &
            'end program main'
        test_mixed_kind_print_in_procedure = expect_output_matches_gfortran( &
            source, 'whole_array_mixed_kind_procedure')
    end function test_mixed_kind_print_in_procedure

end subroutine case_test_session_whole_array_arithmetic_compiler
