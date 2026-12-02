! fo: dispatcher
module ffc_case_test_session_runtime_format_compiler
    implicit none
    private
    public :: case_test_session_runtime_format_compiler
    interface
        subroutine case_test_session_runtime_format_compiler()
        end subroutine case_test_session_runtime_format_compiler
    end interface
end module ffc_case_test_session_runtime_format_compiler

subroutine case_test_session_runtime_format_compiler()
    ! Formatted output interpreted at run time: FORMAT statements, formats in
    ! character variables, nonadvancing output, character array elements under
    ! A editing, F editing into an internal file, G editing and unlimited
    ! format items. Expected output matches gfortran byte for byte.
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== runtime-interpreted format compiler test ==='

    all_passed = .true.
    if (.not. test_format_statement()) all_passed = .false.
    if (.not. test_variable_format_and_advance()) all_passed = .false.
    if (.not. test_descriptors()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: runtime-interpreted formats lower through direct LIRIC session'

contains

    logical function test_format_statement()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: n'//new_line('a')// &
            '  n = 5'//new_line('a')// &
            '  write(*, 100) n, n + 1'//new_line('a')// &
            '  print 100, -n, 0'//new_line('a')// &
            "100 format(i4, ' items', :, i3)"//new_line('a')// &
            'end program main'

        test_format_statement = expect_output(source, &
            '   5 items  6'//new_line('a')// &
            '  -5 items  0'//new_line('a'), &
            scratch_path('ffc_runtime_format_label_test'))
    end function test_format_statement

    logical function test_variable_format_and_advance()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=12) :: fmt'//new_line('a')// &
            '  integer :: i'//new_line('a')// &
            "  fmt = '(a,""="",i3)'"//new_line('a')// &
            "  print fmt, 'k', 42"//new_line('a')// &
            '  do i = 1, 3'//new_line('a')// &
            "    write(*, '(i0,1x)', advance='no') i"//new_line('a')// &
            '  end do'//new_line('a')// &
            "  write(*, '(a)') 'end'"//new_line('a')// &
            'end program main'

        test_variable_format_and_advance = expect_output(source, &
            'k= 42'//new_line('a')// &
            '1 2 3 end'//new_line('a'), &
            scratch_path('ffc_runtime_format_advance_test'))
    end function test_variable_format_and_advance

    logical function test_descriptors()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  character(len=10) :: a(2)'//new_line('a')// &
            '  character(len=16) :: buf'//new_line('a')// &
            "  a(1) = 'left'"//new_line('a')// &
            "  a(2) = 'right'"//new_line('a')// &
            "  print '(a,""|"",a5,""|"")', a(2), a(1)"//new_line('a')// &
            "  write(buf, '(f8.3,i4)') 3.14159, 12"//new_line('a')// &
            "  print '(a,""|"")', buf"//new_line('a')// &
            "  print '(g12.4,""|"",g12.4,""|"")', 0.5, 1234567.0"// &
            new_line('a')// &
            "  print '(*(i0,:,"",""))', 1, 22, 333"//new_line('a')// &
            'end program main'

        test_descriptors = expect_output(source, &
            'right     |left |'//new_line('a')// &
            '   3.142  12    |'//new_line('a')// &
            '  0.5000    |  0.1235E+07|'//new_line('a')// &
            '1,22,333'//new_line('a'), &
            scratch_path('ffc_runtime_format_descriptors_test'))
    end function test_descriptors

end subroutine case_test_session_runtime_format_compiler
