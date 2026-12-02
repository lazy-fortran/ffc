! fo: dispatcher
module ffc_case_test_session_character_literal_print_compiler
    implicit none
    private
    public :: case_test_session_character_literal_print_compiler
    interface
        subroutine case_test_session_character_literal_print_compiler()
        end subroutine case_test_session_character_literal_print_compiler
    end interface
end module ffc_case_test_session_character_literal_print_compiler

subroutine case_test_session_character_literal_print_compiler()
    use ffc_test_support, only: scratch_path, expect_output
    implicit none
    save

    print *, '=== direct session character literal print compiler test ==='

    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '  print *, "hello"'//new_line('a')// &
        'end program main', ' hello'//new_line('a'), &
        scratch_path('ffc_session_character_literal_print_test'))) stop 1

    print *, 'PASS: character literal print lowers through direct LIRIC session'
end subroutine case_test_session_character_literal_print_compiler
