! fo: dispatcher
module ffc_case_test_session_goto_compiler
    implicit none
    private
    public :: case_test_session_goto_compiler
    interface
        subroutine case_test_session_goto_compiler()
        end subroutine case_test_session_goto_compiler
    end interface
end module ffc_case_test_session_goto_compiler

subroutine case_test_session_goto_compiler()
    use ffc_test_support, only: scratch_path, expect_output, expect_exit_status, &
        expect_eof_stderr_and_exit
    implicit none
    save

    print *, '=== direct session goto/pause compiler test ==='

    ! Forward goto skips the dead assignment, lands on the labelled CONTINUE.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: i'//new_line('a')// &
        '    i = 0'//new_line('a')// &
        '    goto 100'//new_line('a')// &
        '    i = 999'//new_line('a')// &
        '100 continue'//new_line('a')// &
        '    print *, i'//new_line('a')// &
        'end program main', &
        '           0'//new_line('a'), &
        scratch_path('ffc_session_goto_forward_test'))) stop 1
    print *, 'PASS: forward goto skips statements'

    ! Backward goto drives a counting loop to completion.
    if (.not. expect_exit_status( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: i'//new_line('a')// &
        '    i = 0'//new_line('a')// &
        '10  i = i + 1'//new_line('a')// &
        '    if (i < 3) goto 10'//new_line('a')// &
        '    stop i'//new_line('a')// &
        'end program main', 3, &
        scratch_path('ffc_session_goto_backward_test'))) stop 1
    print *, 'PASS: backward goto loops until the condition fails'

    ! Computed goto branches to the selector-th label (1-based).
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: choice'//new_line('a')// &
        '    choice = 2'//new_line('a')// &
        '    goto (100, 200, 300), choice'//new_line('a')// &
        '100 print *, "one"'//new_line('a')// &
        '    goto 999'//new_line('a')// &
        '200 print *, "two"'//new_line('a')// &
        '    goto 999'//new_line('a')// &
        '300 print *, "three"'//new_line('a')// &
        '999 continue'//new_line('a')// &
        'end program main', &
        ' two'//new_line('a'), &
        scratch_path('ffc_session_computed_goto_test'))) stop 1
    print *, 'PASS: computed goto selects the second label'

    ! Out-of-range selector falls through to the next statement.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: choice'//new_line('a')// &
        '    choice = 5'//new_line('a')// &
        '    goto (100, 200), choice'//new_line('a')// &
        '    print *, "fell through"'//new_line('a')// &
        '    goto 999'//new_line('a')// &
        '100 print *, "one"'//new_line('a')// &
        '    goto 999'//new_line('a')// &
        '200 print *, "two"'//new_line('a')// &
        '999 continue'//new_line('a')// &
        'end program main', &
        ' fell through'//new_line('a'), &
        scratch_path('ffc_session_computed_goto_oob_test'))) stop 1
    print *, 'PASS: out-of-range computed goto falls through'

    ! A GOTO inside a DO body targets a labeled statement of that body.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: i, s'//new_line('a')// &
        '    s = 0'//new_line('a')// &
        '    do i = 1, 4'//new_line('a')// &
        '        if (i == 2) goto 10'//new_line('a')// &
        '        s = s + i'//new_line('a')// &
        '10      s = s + 100'//new_line('a')// &
        '    end do'//new_line('a')// &
        '    print *, s'//new_line('a')// &
        'end program main', &
        '         408'//new_line('a'), &
        scratch_path('ffc_session_goto_do_body_test'))) stop 1
    print *, 'PASS: goto targets a label inside a DO body'

    ! A GOTO leaves a nested loop and keeps real values from the last pass.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: i, j'//new_line('a')// &
        '    real :: x'//new_line('a')// &
        '    x = 0.0'//new_line('a')// &
        '    do i = 1, 10'//new_line('a')// &
        '        do j = 1, 10'//new_line('a')// &
        '            x = x + 0.5'//new_line('a')// &
        '            if (i*j > 12) goto 50'//new_line('a')// &
        '        end do'//new_line('a')// &
        '    end do'//new_line('a')// &
        '50  print *, i, j, x'//new_line('a')// &
        'end program main', &
        '           2           7   8.50000000    '//new_line('a'), &
        scratch_path('ffc_session_goto_loop_exit_test'))) stop 1
    print *, 'PASS: goto leaves nested loops with real state intact'

    ! Labels and GOTO work in subroutine and function bodies.
    if (.not. expect_output( &
        'integer function f(n)'//new_line('a')// &
        '    integer :: n'//new_line('a')// &
        '    f = 0'//new_line('a')// &
        '    if (n < 0) goto 90'//new_line('a')// &
        '    f = n * 2'//new_line('a')// &
        '    return'//new_line('a')// &
        '90  f = -1'//new_line('a')// &
        'end function f'//new_line('a')// &
        'subroutine s(a)'//new_line('a')// &
        '    real :: a, t'//new_line('a')// &
        '    t = a'//new_line('a')// &
        '10  if (t > 20.0) goto 20'//new_line('a')// &
        '    t = t * 3'//new_line('a')// &
        '    goto 10'//new_line('a')// &
        '20  print *, t'//new_line('a')// &
        'end subroutine s'//new_line('a')// &
        'program main'//new_line('a')// &
        '    integer :: f'//new_line('a')// &
        '    print *, f(3), f(-2)'//new_line('a')// &
        '    call s(2.5)'//new_line('a')// &
        'end program main', &
        '           6          -1'//new_line('a')// &
        '   22.5000000    '//new_line('a'), &
        scratch_path('ffc_session_goto_procedure_test'))) stop 1
    print *, 'PASS: goto lowers inside procedure bodies'

    ! Every arm of an IF construct ends in a GOTO, as in an arithmetic IF:
    ! the GOTO of a later arm must still branch after an earlier arm's GOTO.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: y'//new_line('a')// &
        '    y = 5'//new_line('a')// &
        '    if (y) 100, 200, 300'//new_line('a')// &
        '100 print *, 1'//new_line('a')// &
        '    goto 400'//new_line('a')// &
        '200 print *, 2'//new_line('a')// &
        '    goto 400'//new_line('a')// &
        '300 print *, 3'//new_line('a')// &
        '    if (y < 0) then'//new_line('a')// &
        '        goto 400'//new_line('a')// &
        '    else'//new_line('a')// &
        '        goto 500'//new_line('a')// &
        '    end if'//new_line('a')// &
        '400 print *, 4'//new_line('a')// &
        '500 print *, 5'//new_line('a')// &
        'end program main', &
        '           3'//new_line('a')//'           5'//new_line('a'), &
        scratch_path('ffc_session_goto_if_arms_test'))) stop 1
    print *, 'PASS: goto from every if arm'

    ! A main program followed by an external subroutine keeps its labels.
    if (.not. expect_output( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    integer :: i'//new_line('a')// &
        '    i = 0'//new_line('a')// &
        '10  i = i + 1'//new_line('a')// &
        '    if (i < 3) goto 10'//new_line('a')// &
        '    call show(i)'//new_line('a')// &
        'end program main'//new_line('a')// &
        'subroutine show(k)'//new_line('a')// &
        '    integer :: k'//new_line('a')// &
        '    print *, k'//new_line('a')// &
        'end subroutine show', &
        '           3'//new_line('a'), &
        scratch_path('ffc_session_goto_program_first_test'))) stop 1
    print *, 'PASS: goto in a main program placed before a subroutine'

    ! PAUSE writes its banner to stderr and waits on stdin; end-of-input ends
    ! the job after flushing earlier output, so "after" is never printed (#280).
    if (.not. expect_eof_stderr_and_exit( &
        'program main'//new_line('a')// &
        '    implicit none'//new_line('a')// &
        '    print *, "before"'//new_line('a')// &
        '    pause "halt"'//new_line('a')// &
        '    print *, "after"'//new_line('a')// &
        'end program main', &
        'PAUSE halt'//new_line('a')// &
        'To resume execution, type go.  Other input will terminate the job.'// &
        new_line('a')//' before'//new_line('a'), 0, &
        scratch_path('ffc_session_pause_test'))) stop 1
    print *, 'PASS: pause halts on end-of-input'

    print *, 'PASS: goto and pause lower through direct LIRIC session'
end subroutine case_test_session_goto_compiler
