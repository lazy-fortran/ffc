! fo: dispatcher
module ffc_case_test_session_runtime_character_result_compiler
    implicit none
    private
    public :: case_test_session_runtime_character_result_compiler
    interface
        subroutine case_test_session_runtime_character_result_compiler()
        end subroutine case_test_session_runtime_character_result_compiler
    end interface
end module ffc_case_test_session_runtime_character_result_compiler

subroutine case_test_session_runtime_character_result_compiler()
    ! A runtime-length contained result must transfer its heap descriptor to a
    ! deferred caller, which then owns and can deallocate the returned value.
    ! The executable's own LEN/value assertions are the behavioral oracle;
    ! expect_no_leaks independently checks the transfer and deallocation.
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_no_leaks
    implicit none
    save

    logical :: all_passed
    character(len=:), allocatable :: source

    source = &
        'program main'//new_line('a')// &
        '  character(len=:), allocatable :: r'//new_line('a')// &
        '  r = make(4)'//new_line('a')// &
        '  if (len(r) /= 4) stop 11'//new_line('a')// &
        '  if (r /= "ZZZZ") stop 12'//new_line('a')// &
        '  deallocate(r)'//new_line('a')// &
        '  stop 0'//new_line('a')// &
        'contains'//new_line('a')// &
        '  function make(k) result(s)'//new_line('a')// &
        '    integer, intent(in) :: k'//new_line('a')// &
        '    character(len=k) :: s'//new_line('a')// &
        '    s = repeat("Z", k)'//new_line('a')// &
        '  end function make'//new_line('a')// &
        'end program main'

    all_passed = .true.
    if (.not. expect_exit_status(source, 0, &
            scratch_path('ffc_runtime_character_result_exit'))) all_passed = .false.
    if (.not. expect_no_leaks(source, &
            'runtime_character_result_leak')) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: runtime-length character result transfers ownership'
end subroutine case_test_session_runtime_character_result_compiler
