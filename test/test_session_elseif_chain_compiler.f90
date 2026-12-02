! fo: dispatcher
module ffc_case_test_session_elseif_chain_compiler
    implicit none
    private
    public :: case_test_session_elseif_chain_compiler
    interface
        subroutine case_test_session_elseif_chain_compiler()
        end subroutine case_test_session_elseif_chain_compiler
    end interface
end module ffc_case_test_session_elseif_chain_compiler

subroutine case_test_session_elseif_chain_compiler()
    ! #280: ELSE IF arms must be lowered. lower_if previously ignored
    ! elseif_blocks, so the middle arm of an arithmetic IF (its expr==0 branch
    ! desugars to an elseif) was dropped. Cover the cascade directly.
    use ffc_test_support, only: scratch_path, expect_output, expect_exit_status
    implicit none
    save
    logical :: all_passed

    all_passed = .true.
    print *, '=== ELSE IF cascade compiler test ==='

    if (.not. test_middle_arm_selected()) all_passed = .false.
    if (.not. test_arithmetic_if_zero()) all_passed = .false.
    if (.not. test_logical_connectives()) all_passed = .false.

    if (all_passed) then
        print *, 'PASS: ELSE IF cascades lower through direct LIRIC session'
    else
        print *, 'FAIL: ELSE IF cascade test failed'
    end if
    if (.not. all_passed) stop 1

contains

    logical function test_middle_arm_selected()
        ! x==2 must select the second elseif arm and merge r at the join.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: x, r'//new_line('a')// &
            '  x = 2'//new_line('a')// &
            '  if (x == 1) then'//new_line('a')// &
            '    r = 10'//new_line('a')// &
            '  else if (x == 2) then'//new_line('a')// &
            '    r = 20'//new_line('a')// &
            '  else if (x == 3) then'//new_line('a')// &
            '    r = 30'//new_line('a')// &
            '  else'//new_line('a')// &
            '    r = 99'//new_line('a')// &
            '  end if'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main'
        test_middle_arm_selected = expect_output( &
            source, '          20'//new_line('a'), scratch_path('ffc_elseif_mid_test'))
    end function test_middle_arm_selected

    logical function test_arithmetic_if_zero()
        ! Arithmetic IF with a zero operand must take the equal (==0) arm, which
        ! FortFront desugars into an ELSE IF (expr == 0) GOTO branch.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: x'//new_line('a')// &
            '  x = 0'//new_line('a')// &
            '  if (x) 10, 20, 30'//new_line('a')// &
            '10 stop 1'//new_line('a')// &
            '20 stop 2'//new_line('a')// &
            '30 stop 3'//new_line('a')// &
            'end program main'
        ! The equal arm jumps to label 20, which stops with code 2.
        test_arithmetic_if_zero = expect_exit_status( &
            source, 2, scratch_path('ffc_arith_if_zero_test'))
    end function test_arithmetic_if_zero

    logical function test_logical_connectives()
        ! .and./.or./.eqv./.neqv. combine sub-conditions in an IF (#270). Each
        ! satisfied connective adds 1 to r; the final value confirms all four.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: a, b, r'//new_line('a')// &
            '  logical :: p, q'//new_line('a')// &
            '  a = 1; b = 2; r = 0'//new_line('a')// &
            '  p = .true.; q = .false.'//new_line('a')// &
            '  if (a == 1 .and. b == 2) r = r + 1'//new_line('a')// &
            '  if (a == 9 .or. b == 2) r = r + 1'//new_line('a')// &
            '  if (p .eqv. .true.) r = r + 1'//new_line('a')// &
            '  if (p .neqv. q) r = r + 1'//new_line('a')// &
            '  print *, r'//new_line('a')// &
            'end program main'
        test_logical_connectives = expect_output( &
            source, '           4'//new_line('a'), scratch_path('ffc_logical_conn_test'))
    end function test_logical_connectives

end subroutine case_test_session_elseif_chain_compiler
