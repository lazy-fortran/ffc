! fo: dispatcher
module ffc_case_test_session_associate_compiler
    implicit none
    private
    public :: case_test_session_associate_compiler
    interface
        subroutine case_test_session_associate_compiler()
        end subroutine case_test_session_associate_compiler
    end interface
end module ffc_case_test_session_associate_compiler

subroutine case_test_session_associate_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session associate compiler test ==='

    all_passed = .true.
    if (.not. test_associate_scalar_alias()) all_passed = .false.
    if (.not. test_associate_scalar_write_alias()) all_passed = .false.
    if (.not. test_associate_expression_selector()) all_passed = .false.
    if (.not. test_associate_rank2_expression_selector()) all_passed = .false.
    if (.not. test_associate_rank3_expression_selector()) all_passed = .false.
    if (.not. test_associate_two_names()) all_passed = .false.
    if (.not. test_associate_scope_drops_binding()) all_passed = .false.
    if (.not. test_associate_print_value()) all_passed = .false.
    if (.not. test_associate_real_expr_alias()) all_passed = .false.
    if (.not. test_associate_kind_constant_selector()) all_passed = .false.
    if (.not. test_associate_kind_constant_expression()) all_passed = .false.
    if (.not. test_associate_complex_component_kind()) all_passed = .false.
    if (.not. test_associate_complex_function_result()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: associate constructs lower through direct LIRIC'

contains

    logical function test_associate_scalar_alias()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: n'//new_line('a')// &
            'n = 7'//new_line('a')// &
            'associate (x => n)'//new_line('a')// &
            '    stop x'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_scalar_alias = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_associate_scalar'))
    end function test_associate_scalar_alias

    logical function test_associate_scalar_write_alias()
        ! A bare scalar selector is an alias, so a write through the associate
        ! name must update the original variable after END ASSOCIATE.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: n'//new_line('a')// &
            'n = 7'//new_line('a')// &
            'associate (x => n)'//new_line('a')// &
            '    x = x + 1'//new_line('a')// &
            'end associate'//new_line('a')// &
            'print *, n'//new_line('a')// &
            'end program main'

        test_associate_scalar_write_alias = expect_output( &
            source, '           8'//new_line('a'), &
            scratch_path('ffc_session_associate_scalar_write'))
    end function test_associate_scalar_write_alias

    logical function test_associate_expression_selector()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: a'//new_line('a')// &
            'integer :: b'//new_line('a')// &
            'a = 3'//new_line('a')// &
            'b = 5'//new_line('a')// &
            'associate (s => a + b)'//new_line('a')// &
            '    stop s'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_expression_selector = expect_exit_status( &
            source, 8, &
            scratch_path('ffc_session_associate_expr'))
    end function test_associate_expression_selector

    logical function test_associate_rank2_expression_selector()
        ! An array-valued expression selector is materialized once.  Check both
        ! the rank-2 shape and column-major element order through the associate
        ! name, without relying on a source-array alias.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: a(2,3), b(2,3), code'//new_line('a')// &
            'a(1,1) = 1'//new_line('a')// &
            'a(2,1) = 2'//new_line('a')// &
            'a(1,2) = 3'//new_line('a')// &
            'a(2,2) = 4'//new_line('a')// &
            'a(1,3) = 5'//new_line('a')// &
            'a(2,3) = 6'//new_line('a')// &
            'b = 10'//new_line('a')// &
            'code = 0'//new_line('a')// &
            'associate (s => a + b)'//new_line('a')// &
            '    if (s(1,1) /= 11 .or. s(2,1) /= 12) code = 1'//new_line('a')// &
            '    if (s(1,2) /= 13 .or. s(2,2) /= 14) code = 1'//new_line('a')// &
            '    if (s(1,3) /= 15 .or. s(2,3) /= 16) code = 1'//new_line('a')// &
            'end associate'//new_line('a')// &
            'if (code == 0) stop 37'//new_line('a')// &
            'stop 1'//new_line('a')// &
            'end program main'

        test_associate_rank2_expression_selector = expect_exit_status( &
            source, 37, scratch_path('ffc_session_associate_rank2_expr'))
    end function test_associate_rank2_expression_selector

    logical function test_associate_rank3_expression_selector()
        ! Rank-3 expression selectors retain their shape and column-major
        ! values when materialized for the associate name.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: a(2,2,2), b(2,2,2), code'//new_line('a')// &
            'a = reshape((/1,2,3,4,5,6,7,8/), (/2,2,2/))'//new_line('a')// &
            'b = 10'//new_line('a')// &
            'code = 0'//new_line('a')// &
            'associate (s => a + b)'//new_line('a')// &
            '    if (s(1,1,1) /= 11 .or. s(2,1,1) /= 12) code = 1'//new_line('a')// &
            '    if (s(1,2,1) /= 13 .or. s(2,2,1) /= 14) code = 1'//new_line('a')// &
            '    if (s(1,1,2) /= 15 .or. s(2,1,2) /= 16) code = 1'//new_line('a')// &
            '    if (s(1,2,2) /= 17 .or. s(2,2,2) /= 18) code = 1'//new_line('a')// &
            'end associate'//new_line('a')// &
            'if (code == 0) stop 38'//new_line('a')// &
            'stop 1'//new_line('a')// &
            'end program main'

        test_associate_rank3_expression_selector = expect_exit_status( &
            source, 38, scratch_path('ffc_session_associate_rank3_expr'))
    end function test_associate_rank3_expression_selector

    logical function test_associate_two_names()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: p'//new_line('a')// &
            'integer :: q'//new_line('a')// &
            'p = 4'//new_line('a')// &
            'q = 6'//new_line('a')// &
            'associate (u => p, v => q)'//new_line('a')// &
            '    stop u + v'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_two_names = expect_exit_status( &
            source, 10, &
            scratch_path('ffc_session_associate_two'))
    end function test_associate_two_names

    logical function test_associate_scope_drops_binding()
        ! The associate name is scoped to the construct; afterwards the original
        ! variable controls the result. Reuse the same identifier outside.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: n'//new_line('a')// &
            'n = 2'//new_line('a')// &
            'associate (x => n)'//new_line('a')// &
            '    stop x'//new_line('a')// &
            'end associate'//new_line('a')// &
            'stop 99'//new_line('a')// &
            'end program main'

        test_associate_scope_drops_binding = expect_exit_status( &
            source, 2, &
            scratch_path('ffc_session_associate_scope'))
    end function test_associate_scope_drops_binding

    logical function test_associate_print_value()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'integer :: n'//new_line('a')// &
            'n = 42'//new_line('a')// &
            'associate (x => n)'//new_line('a')// &
            '    print *, x'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_print_value = expect_output( &
            source, '          42'//new_line('a'), &
            scratch_path('ffc_session_associate_print'))
    end function test_associate_print_value

    logical function test_associate_real_expr_alias()
        ! A real-valued expression selector must lower at its own (real) kind,
        ! be usable in a further real expression, and print correctly. This
        ! guards the f32 selector path (val * 2.0).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'real :: val'//new_line('a')// &
            'real :: out'//new_line('a')// &
            'val = 3.0'//new_line('a')// &
            'associate (scaled => val * 2.0)'// &
            new_line('a')// &
            '    out = scaled + 1.0'//new_line('a')// &
            '    print *, out'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_real_expr_alias = expect_output( &
            source, '   7.00000000    '//new_line('a'), &
            scratch_path('ffc_session_associate_real_expr'))
    end function test_associate_real_expr_alias

    logical function test_associate_kind_constant_selector()
        ! An ISO_FORTRAN_ENV kind constant is a named integer constant: the
        ! associate name must carry its value (4 for int32), not the default
        ! zero of an unresolved identifier. Matches gfortran.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'use, intrinsic :: iso_fortran_env, only: int32'// &
            new_line('a')// &
            'implicit none'//new_line('a')// &
            'associate (k => int32)'//new_line('a')// &
            '    print *, k'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_kind_constant_selector = expect_output( &
            source, '           4'//new_line('a'), &
            scratch_path('ffc_session_associate_kind_const'))
    end function test_associate_kind_constant_selector

    logical function test_associate_kind_constant_expression()
        ! The bound constant stays usable in further integer expressions and
        ! keeps its own kind number (int64 is 8).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'use, intrinsic :: iso_fortran_env, only: int8, int64'// &
            new_line('a')// &
            'implicit none'//new_line('a')// &
            'associate (k => int64, m => int8)'//new_line('a')// &
            '    stop k + m'//new_line('a')// &
            'end associate'//new_line('a')// &
            'end program main'

        test_associate_kind_constant_expression = expect_exit_status( &
            source, 9, &
            scratch_path('ffc_session_associate_kind_expr'))
    end function test_associate_kind_constant_expression

    logical function test_associate_complex_component_kind()
        ! KIND of %RE/%IM is fixed by the complex kind, including through an
        ! ASSOCIATE alias.  The values and kinds agree with gfortran.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'use, intrinsic :: iso_fortran_env, only: real32, real64'//new_line('a')// &
            'implicit none'//new_line('a')// &
            'complex(real32) :: w'//new_line('a')// &
            'complex(real64) :: z'//new_line('a')// &
            'w = cmplx(3.0_real32, 4.0_real32, kind=real32)'//new_line('a')// &
            'z = cmplx(1.0_real64, 2.0_real64, kind=real64)'//new_line('a')// &
            'if (kind(w%re) /= real32) stop 1'//new_line('a')// &
            'if (kind(w%im) /= real32) stop 2'//new_line('a')// &
            'if (kind(z%re) /= real64) stop 3'//new_line('a')// &
            'associate (k => z)'//new_line('a')// &
            '    if (kind(k%im) /= real64) stop 4'//new_line('a')// &
            '    if (k%re /= 1.0_real64 .or. k%im /= 2.0_real64) stop 5'//new_line('a')// &
            'end associate'//new_line('a')// &
            'stop 37'//new_line('a')// &
            'end program main'

        test_associate_complex_component_kind = expect_exit_status( &
            source, 37, scratch_path('ffc_session_associate_complex_kind'))
    end function test_associate_complex_component_kind

    logical function test_associate_complex_function_result()
        ! A contained complex function returns through an sret buffer.  The
        ! selector is evaluated once and both components remain available in
        ! the associate scope, for either supported complex kind.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            'use, intrinsic :: iso_fortran_env, only: real32, real64'//new_line('a')// &
            'implicit none'//new_line('a')// &
            'complex(real32) :: a'//new_line('a')// &
            'complex(real64) :: b'//new_line('a')// &
            'a = cmplx(3.0_real32, 4.0_real32, kind=real32)'//new_line('a')// &
            'b = cmplx(1.0_real64, 2.0_real64, kind=real64)'//new_line('a')// &
            'associate (x => id4(a), y => id8(b))'//new_line('a')// &
            '    if (kind(x%re) /= real32 .or. kind(x%im) /= real32) stop 1'//new_line('a')// &
            '    if (kind(y%re) /= real64 .or. kind(y%im) /= real64) stop 2'//new_line('a')// &
            '    if (x%re /= 3.0_real32 .or. x%im /= 4.0_real32) stop 3'//new_line('a')// &
            '    if (y%re /= 1.0_real64 .or. y%im /= 2.0_real64) stop 4'//new_line('a')// &
            'end associate'//new_line('a')// &
            'stop 37'//new_line('a')// &
            'contains'//new_line('a')// &
            'complex(real32) function id4(v)'//new_line('a')// &
            '    complex(real32), intent(in) :: v'//new_line('a')// &
            '    id4 = v'//new_line('a')// &
            'end function id4'//new_line('a')// &
            'complex(real64) function id8(v)'//new_line('a')// &
            '    complex(real64), intent(in) :: v'//new_line('a')// &
            '    id8 = v'//new_line('a')// &
            'end function id8'//new_line('a')// &
            'end program main'

        test_associate_complex_function_result = expect_exit_status( &
            source, 37, scratch_path('ffc_session_associate_complex_result'))
    end function test_associate_complex_function_result

end subroutine case_test_session_associate_compiler
